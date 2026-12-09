"""Read-only SQLite tool for employee profile and transaction lookups."""

import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .config import DB_PATH
from .llm import extract_message_text

logger = logging.getLogger(__name__)
MAX_HR_RESULT_ROWS = 100


@dataclass
class ToolResult:
    name: str
    documents: list[Document]
    detail: str | None = None


class LLMGeneratedSQLTool:
    """Generate and safely execute one role-scoped SQLite query."""

    name = "llm_sql_database"
    table_columns = {
        "employees": {
            "id", "first_name", "last_name", "sex", "department", "role", "salary",
            "years_of_expertise", "sick_leave_days", "paid_time_off_days",
            "mental_health_leave_days", "maternity_leave_days", "paternity_leave_days",
            "absent_days_jan", "absent_days_feb", "absent_days_mar", "absent_days_apr",
            "absent_days_may", "absent_days_jun", "absent_days_jul", "absent_days_aug",
            "absent_days_sep", "absent_days_oct", "absent_days_nov", "absent_days_dec",
            "hire_date", "work_mode", "office_location", "health_plan", "performance_rating",
        },
        "expense_claims": {
            "id", "employee_id", "category", "amount", "submitted_date", "status", "description",
        },
        "leave_requests": {
            "id", "employee_id", "leave_type", "start_date", "end_date", "days", "status", "approver",
        },
        "payroll_history": {
            "id", "employee_id", "pay_month", "gross_pay", "tax_deducted",
            "benefits_deducted", "bonus", "net_pay", "paid_date",
        },
        "training_enrollments": {
            "id", "employee_id", "course_name", "category", "cost", "status", "completion_date",
        },
    }
    sql_keywords = {
        "select", "from", "where", "and", "group", "by", "order", "asc", "desc", "limit",
        "as", "like", "in", "between", "distinct", "having", "is", "null", "not",
        "case", "when", "then", "else", "end",
    }
    sql_functions = {
        "sum", "count", "avg", "min", "max", "round", "coalesce", "strftime",
        "lower", "upper", "substr",
    }
    forbidden_words = re.compile(
        r"\b(insert|update|delete|drop|alter|create|attach|pragma|union|join)\b",
        re.IGNORECASE,
    )
    string_literal = re.compile(r"'(?:''|[^'])*'")

    def __init__(self, llm: Any):
        self.llm = llm
        self.validation_failures = 0

    def generate_sql(
        self,
        question: str,
        access_level: str = "employee",
        previous_error: str | None = None,
    ) -> str:
        is_hr = access_level == "hr"
        scope_instructions = (
            "HR users may query company-wide records and do not need an employee_id filter."
            if is_hr else
            "Every employees query must include `WHERE id = :employee_id`. Every other "
            "table query must include `employee_id = :employee_id` as a direct top-level "
            "WHERE condition. Do not use OR or NOT."
        )
        correction = (
            f"\nThe previous query failed validation or execution: {previous_error}\n"
            "Correct that issue and return a safe query."
            if previous_error else ""
        )
        prompt = f"""Generate exactly one SQLite SELECT query to answer this employee-portal question.
Return SQL only, with no Markdown, explanation, comments, or semicolon.
Today's date is {date.today().isoformat()}. Use it when interpreting relative dates.

Allowed tables and columns:
- employees: {', '.join(sorted(self.table_columns['employees']))}
- expense_claims: {', '.join(sorted(self.table_columns['expense_claims']))}
- leave_requests: {', '.join(sorted(self.table_columns['leave_requests']))}
- payroll_history: {', '.join(sorted(self.table_columns['payroll_history']))}
- training_enrollments: {', '.join(sorted(self.table_columns['training_enrollments']))}

Use exactly one table. Allowed analytical functions are SUM, COUNT, AVG, MIN, MAX, ROUND,
COALESCE, strftime, LOWER, UPPER, and SUBSTR. You may use simple AS aliases, WHERE
filters, GROUP BY, HAVING, ORDER BY, and LIMIT. LIKE, IN, BETWEEN, DISTINCT, CASE WHEN
... THEN ... ELSE ... END, and IS NULL are allowed. NOT is available only to HR queries.
Never use JOIN, UNION, subqueries, SELECT *, or any unlisted table or column.
Storage formats and exact case-sensitive values:
- expense_claims.submitted_date and payroll_history.pay_month use YYYY-MM (for example,
  '2026-09'). Filter them with = or LIKE '2026-%'; do not call strftime() on these columns.
- leave_requests.start_date/end_date, payroll_history.paid_date, and
  training_enrollments.completion_date use YYYY-MM-DD.
- expense_claims.category: 'Travel', 'Meals', 'Equipment', 'Training', 'Books'.
- expense_claims.status: 'Pending', 'Approved', 'Paid', 'Rejected'.
- leave_requests.leave_type: 'PTO', 'Sick', 'Mental Health', 'Volunteer'.
- leave_requests.status: 'Approved', 'Pending', 'Rejected'.
- training_enrollments.status: 'Completed', 'In Progress', 'Approved'.
For two-part questions on one table, such as September net pay AND 2026 bonus, use CASE
WHEN or return all relevant 2026 rows.
{scope_instructions}
HR result sets are capped at {MAX_HR_RESULT_ROWS} rows by the application. Use ORDER BY for deterministic ordering when listing records.
Use :employee_id only as a bound parameter when needed, and do not add a semicolon.

Question: {question}{correction}"""
        response = self.llm.invoke(prompt)
        sql = extract_message_text(response)
        sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
        return sql

    def _check_forbidden_syntax(self, sql: str, access_level: str) -> str:
        is_hr = access_level == "hr"
        raw = sql.strip()
        lowered = " ".join(raw.lower().split())
        if not lowered.startswith("select "):
            raise ValueError("Only a single read-only SELECT query is allowed.")
        if any(marker in lowered for marker in (";", "--", "/*", "*/")):
            raise ValueError("Query contains forbidden statement or comment syntax.")
        if "password_hash" in lowered:
            raise ValueError("Access to password_hash is forbidden.")

        sanitized = " ".join(self.string_literal.sub(" STRING ", lowered).split())
        if "'" in sanitized:
            raise ValueError("Query contains an invalid string literal.")
        if self.forbidden_words.search(sanitized):
            raise ValueError("Only read-only analytical SQL is allowed.")
        if not is_hr:
            if re.search(r"\bor\b", sanitized):
                raise ValueError("OR filters are not allowed in employee-scoped queries.")
            if re.search(r"\bnot\b", sanitized):
                raise ValueError("NOT expressions are not allowed in employee-scoped queries.")
        return sanitized

    @classmethod
    def _validate_asterisks(cls, sanitized: str) -> None:
        """Allow multiplication while rejecting wildcard column selection."""
        expression = re.sub(r"\bcount\s*\(\s*\*\s*\)", "count ( id )", sanitized)
        for index, character in enumerate(expression):
            if character != "*":
                continue
            left = expression[:index].rstrip()
            right = expression[index + 1:].lstrip()
            if not left or not right or left.endswith("."):
                raise ValueError("Wildcard expressions are not allowed.")

            left_match = re.search(r"([a-z_][a-z0-9_]*|\d+(?:\.\d+)?|\))$", left)
            right_expression = right
            if right_expression.startswith(("+", "-")):
                right_expression = right_expression[1:].lstrip()
            right_match = re.match(r"([a-z_][a-z0-9_]*|\d+(?:\.\d+)?|\()", right_expression)
            if not left_match or not right_match:
                raise ValueError("Wildcard expressions are not allowed.")
            if left_match.group(1) in cls.sql_keywords or right_match.group(1) in cls.sql_keywords:
                raise ValueError("Wildcard expressions are not allowed.")

    def _extract_approved_table(self, sanitized: str) -> str:
        if len(re.findall(r"\bselect\b", sanitized)) != 1:
            raise ValueError("Subqueries are not allowed.")
        if len(re.findall(r"\bfrom\b", sanitized)) != 1:
            raise ValueError("The query must use exactly one FROM table.")

        table_match = re.search(r"\bfrom\s+([a-z_][a-z0-9_]*)\b", sanitized)
        if not table_match or table_match.group(1) not in self.table_columns:
            raise ValueError("The query must use exactly one approved table.")
        table = table_match.group(1)
        from_clause = sanitized[table_match.start():]
        if not re.match(
            rf"\bfrom\s+{re.escape(table)}(?:\s+(?:where|group\s+by|having|order\s+by|limit)\b|\s*$)",
            from_clause,
        ):
            raise ValueError("Aliases and additional FROM tables are not allowed.")

        self._validate_asterisks(sanitized)
        return table

    def _validate_identifiers(self, sanitized: str, table: str, access_level: str) -> None:
        is_hr = access_level == "hr"
        parameters = re.findall(r":[a-z_][a-z0-9_]*", sanitized)
        if any(parameter != ":employee_id" for parameter in parameters):
            raise ValueError("Only the :employee_id bound parameter is allowed.")
        token_sql = re.sub(r":employee_id\b", " ", sanitized)

        # Alias labels are not table columns; validate the expression before AS.
        select_end = token_sql.find(" from ")
        identifier_sql = token_sql
        if select_end >= 0:
            aliases = set(
                re.findall(
                    r"\bas\s+([a-z_][a-z0-9_]*)\b", token_sql[:select_end]
                )
            )
            select_clause_for_identifiers = re.sub(
                r"\s+as\s+[a-z_][a-z0-9_]*\b", "", token_sql[:select_end]
            )
            identifier_sql = select_clause_for_identifiers + token_sql[select_end:]

        allowed_punctuation = set("_,:().=<>!+-*/'")
        if not all(
            character.isalnum() or character.isspace() or character in allowed_punctuation
            for character in token_sql
        ):
            raise ValueError("Query contains unsupported SQL syntax.")

        identifiers = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", identifier_sql))
        allowed_identifiers = (
            self.table_columns[table] | self.sql_keywords | self.sql_functions | {table, "string"}
        )
        if select_end >= 0:
            allowed_identifiers |= aliases
        if is_hr:
            allowed_identifiers.add("or")
        if not identifiers <= allowed_identifiers:
            raise ValueError("The query requested an unapproved column or SQL keyword.")

        qualified_columns = re.findall(
            r"\b([a-z_][a-z0-9_]*)\s*\.\s*([a-z_][a-z0-9_]*)\b", token_sql
        )
        if any(prefix != table or column not in self.table_columns[table]
               for prefix, column in qualified_columns):
            raise ValueError("Qualified columns must belong to the selected table.")

    def _validate_employee_scope(self, sanitized: str, table: str, access_level: str) -> None:
        if access_level == "hr":
            return
        where_match = re.search(
            r"\bwhere\s+(.+?)(?=\s+group\s+by\b|\s+having\b|\s+order\s+by\b|\s+limit\b|$)",
            sanitized,
        )
        if where_match is None:
            raise ValueError("Employee-scoped queries must include a WHERE clause.")
        scope_column = "id" if table == "employees" else "employee_id"
        scope_pattern = re.compile(
            rf"(?:{re.escape(table)}\s*\.\s*)?{scope_column}\s*=\s*:employee_id"
        )
        expression = where_match.group(1)
        conjuncts = []
        depth = 0
        start = 0
        index = 0
        while index < len(expression):
            character = expression[index]
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
            elif depth == 0:
                has_left_boundary = (
                    index == 0
                    or not (expression[index - 1].isalnum() or expression[index - 1] == "_")
                )
                conjunction = (
                    re.match(r"and\b", expression[index:]) if has_left_boundary else None
                )
                if conjunction:
                    conjuncts.append(expression[start:index].strip())
                    index += conjunction.end()
                    start = index
                    continue
            index += 1
        conjuncts.append(expression[start:].strip())

        def strip_outer_parentheses(condition: str) -> str:
            while condition.startswith("(") and condition.endswith(")"):
                nested_depth = 0
                wraps_expression = True
                for position, character in enumerate(condition):
                    if character == "(":
                        nested_depth += 1
                    elif character == ")":
                        nested_depth -= 1
                        if nested_depth == 0 and position != len(condition) - 1:
                            wraps_expression = False
                            break
                if not wraps_expression or nested_depth != 0:
                    break
                condition = condition[1:-1].strip()
            return condition

        if not any(scope_pattern.fullmatch(strip_outer_parentheses(term)) for term in conjuncts):
            raise ValueError("Query must be scoped to the logged-in employee.")

    def validate_sql(self, sql: str, access_level: str = "employee") -> None:
        """Reject anything beyond one read-only analytical SELECT for this role."""
        sanitized = self._check_forbidden_syntax(sql, access_level)
        table = self._extract_approved_table(sanitized)
        self._validate_identifiers(sanitized, table, access_level)
        self._validate_employee_scope(sanitized, table, access_level)

    def _execute(self, sql: str, employee_id: str | None, access_level: str) -> ToolResult:
        self.validate_sql(sql, access_level=access_level)
        if not os.path.exists(DB_PATH):
            return ToolResult(self.name, [], "Database not available")

        db_uri = f"{Path(DB_PATH).resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(db_uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(sql, {"employee_id": employee_id})
            if access_level == "hr":
                rows = cursor.fetchmany(MAX_HR_RESULT_ROWS + 1)
                was_capped = len(rows) > MAX_HR_RESULT_ROWS
                rows = rows[:MAX_HR_RESULT_ROWS]
            else:
                rows = cursor.fetchall()
                was_capped = False

        table_match = re.search(r"\bfrom\s+([a-z_][a-z0-9_]*)\b", sql, re.IGNORECASE)
        source = f"database:{table_match.group(1)}" if table_match else "database:unknown"
        documents = [
            Document(
                page_content=f"SQL query result: {json.dumps(dict(row), default=str)}",
                metadata={"source": source, "sql": sql},
            )
            for row in rows
        ]
        if was_capped:
            documents.append(Document(
                page_content=(
                    f"The HR query result was capped at {MAX_HR_RESULT_ROWS} rows; "
                    "additional rows were omitted."
                ),
                metadata={"source": source, "sql": sql, "result_capped": True},
            ))
        return ToolResult(self.name, documents, sql)

    def run(
        self,
        question: str,
        employee_id: str | None,
        access_level: str = "employee",
    ) -> ToolResult:
        try:
            sql = self.generate_sql(question, access_level=access_level)
        except Exception as exc:
            logger.warning("SQL generation failed: %s", exc)
            return ToolResult(self.name, [], f"SQL not run: {exc}")

        try:
            return self._execute(sql, employee_id, access_level)
        except Exception as first_error:
            first_error_message = str(first_error)
            self.validation_failures += 1
            logger.warning("SQL attempt failed; requesting one correction: %s", first_error_message)

        try:
            corrected_sql = self.generate_sql(
                question,
                access_level=access_level,
                previous_error=first_error_message,
            )
            return self._execute(corrected_sql, employee_id, access_level)
        except Exception as retry_error:
            logger.warning("Corrected SQL attempt failed: %s", retry_error)
            return ToolResult(self.name, [], f"SQL not run: {retry_error}")
