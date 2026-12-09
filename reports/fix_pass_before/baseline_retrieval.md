# Retrieval Evaluation Report — Phase 0 Baseline

**Mode:** `bm25-only`  |  **k = 5**  |  **Questions: 25**

## Overall Metrics

| Group         | N  | Hit@1  | Hit@3  | Hit@5  | Recall@5 | MRR    | nDCG@5 |
| ------------- | -- | ------ | ------ | ------ | -------- | ------ | ------ |
| All questions | 25 | 0.6400 | 0.8000 | 0.8000 | 0.8000   | 0.7133 | 0.7357 |

## Breakdown by Extraction Method

| Group | N  | Hit@1  | Hit@3  | Hit@5  | Recall@5 | MRR    | nDCG@5 |
| ----- | -- | ------ | ------ | ------ | -------- | ------ | ------ |
| ocr   | 4  | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| seed  | 10 | 0.6000 | 0.8000 | 0.8000 | 0.8000   | 0.7000 | 0.7262 |
| text  | 11 | 0.5455 | 0.7273 | 0.7273 | 0.7273   | 0.6212 | 0.6483 |

## Breakdown by Question Type

| Group    | N  | Hit@1  | Hit@3  | Hit@5  | Recall@5 | MRR    | nDCG@5 |
| -------- | -- | ------ | ------ | ------ | -------- | ------ | ------ |
| exact_id | 4  | 0.2500 | 0.2500 | 0.2500 | 0.2500   | 0.2500 | 0.2500 |
| ocr      | 4  | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| policy   | 7  | 0.7143 | 1.0000 | 1.0000 | 1.0000   | 0.8333 | 0.8758 |
| seed     | 10 | 0.6000 | 0.8000 | 0.8000 | 0.8000   | 0.7000 | 0.7262 |

## Breakdown by Access Level

| Group    | N  | Hit@1  | Hit@3  | Hit@5  | Recall@5 | MRR    | nDCG@5 |
| -------- | -- | ------ | ------ | ------ | -------- | ------ | ------ |
| employee | 22 | 0.6818 | 0.8182 | 0.8182 | 0.8182   | 0.7500 | 0.7679 |
| hr       | 3  | 0.3333 | 0.6667 | 0.6667 | 0.6667   | 0.4444 | 0.5000 |

## Breakdown by Document

| Group                                     | N | Hit@1  | Hit@3  | Hit@5  | Recall@5 | MRR    | nDCG@5 |
| ----------------------------------------- | - | ------ | ------ | ------ | -------- | ------ | ------ |
| benefits_guide.pdf                        | 3 | 0.6667 | 0.6667 | 0.6667 | 0.6667   | 0.6667 | 0.6667 |
| company_guide:Company holidays            | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| company_guide:Expense reimbursement       | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| company_guide:HR service-level agreement  | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| company_guide:IT support                  | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| company_guide:Laptop refresh cycle        | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| company_guide:Learning and development    | 1 | 0.0000 | 1.0000 | 1.0000 | 1.0000   | 0.5000 | 0.6309 |
| company_guide:Payroll schedule            | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000   | 0.0000 | 0.0000 |
| company_guide:Remote-work stipend         | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000   | 0.0000 | 0.0000 |
| company_guide:Security incident reporting | 1 | 0.0000 | 1.0000 | 1.0000 | 1.0000   | 0.5000 | 0.6309 |
| company_guide:Travel per-diem             | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| employee_handbook.pdf                     | 2 | 0.0000 | 0.5000 | 0.5000 | 0.5000   | 0.2500 | 0.3155 |
| leave_policy_report.pdf                   | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| onboarding_policy.pdf                     | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| return_to_office_policy.pdf               | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| salary_bands_report.pdf                   | 2 | 0.0000 | 0.5000 | 0.5000 | 0.5000   | 0.1667 | 0.2500 |
| scanned_hr_audit_memo_2026.pdf            | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |
| scanned_remote_work_addendum_2026.pdf     | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000   | 1.0000 | 1.0000 |

## Per-Question Detail

| #  | Q                                                                       | Expected Source                           | Type     | Rank | Hit? |
| -- | ----------------------------------------------------------------------- | ----------------------------------------- | -------- | ---- | ---- |
| 1  | What are the core conduct expectations?                                 | employee_handbook.pdf                     | policy   | 2    | ✓    |
| 2  | What should I complete during my first 30 days?                         | onboarding_policy.pdf                     | policy   | 1    | ✓    |
| 3  | How often am I expected to work from the office?                        | return_to_office_policy.pdf               | policy   | 1    | ✓    |
| 4  | What salary band applies to a senior engineer?                          | salary_bands_report.pdf                   | policy   | 3    | ✓    |
| 5  | What health plan benefits and copays are available?                     | benefits_guide.pdf                        | policy   | 1    | ✓    |
| 6  | How much paid leave can employees take?                                 | leave_policy_report.pdf                   | policy   | 1    | ✓    |
| 7  | What does benefits matrix row BEN-063 say about emergency authorizatio… | benefits_guide.pdf                        | exact_id | —    | ✗    |
| 8  | What is the emergency out-of-network pre-authorization exception?       | benefits_guide.pdf                        | exact_id | 1    | ✓    |
| 9  | What destination and lodging cap are listed for schedule TRV-068?       | employee_handbook.pdf                     | exact_id | —    | ✗    |
| 10 | What role and band minimum are listed for role NC-087?                  | salary_bands_report.pdf                   | exact_id | —    | ✗    |
| 11 | What does the signed 2026 international remote-work addendum allow?     | scanned_remote_work_addendum_2026.pdf     | ocr      | 1    | ✓    |
| 12 | What ergonomic chair amount supersedes the older allowance?             | scanned_remote_work_addendum_2026.pdf     | ocr      | 1    | ✓    |
| 13 | How many paid bereavement days does the 2026 appendix grant for immedi… | leave_policy_report.pdf                   | ocr      | 1    | ✓    |
| 14 | What is the Q4 2026 merit pool and executive approval threshold?        | scanned_hr_audit_memo_2026.pdf            | ocr      | 1    | ✓    |
| 15 | When is payroll processed?                                              | company_guide:Payroll schedule            | seed     | —    | ✗    |
| 16 | Where can I get IT support?                                             | company_guide:IT support                  | seed     | 1    | ✓    |
| 17 | What is the HR service-level agreement?                                 | company_guide:HR service-level agreement  | seed     | 1    | ✓    |
| 18 | What is the remote-work stipend?                                        | company_guide:Remote-work stipend         | seed     | —    | ✗    |
| 19 | How many company holidays do we get?                                    | company_guide:Company holidays            | seed     | 1    | ✓    |
| 20 | What is the expense reimbursement process?                              | company_guide:Expense reimbursement       | seed     | 1    | ✓    |
| 21 | How does the learning and development budget work?                      | company_guide:Learning and development    | seed     | 2    | ✓    |
| 22 | What is the travel per-diem policy?                                     | company_guide:Travel per-diem             | seed     | 1    | ✓    |
| 23 | How do I report a security incident?                                    | company_guide:Security incident reporting | seed     | 2    | ✓    |
| 24 | What is the return to office schedule?                                  | return_to_office_policy.pdf               | policy   | 1    | ✓    |
| 25 | What are the laptop refresh cycle guidelines?                           | company_guide:Laptop refresh cycle        | seed     | 1    | ✓    |

## Missed Queries (5)

- **Q:** What does benefits matrix row BEN-063 say about emergency authorization?
  - Expected: `benefits_guide.pdf`
  - Top retrieved: ['benefits_guide.pdf', 'company_guide:Payroll schedule', 'benefits_guide.pdf']

- **Q:** What destination and lodging cap are listed for schedule TRV-068?
  - Expected: `employee_handbook.pdf`
  - Top retrieved: ['employee_handbook.pdf', 'return_to_office_policy.pdf', 'return_to_office_policy.pdf']

- **Q:** What role and band minimum are listed for role NC-087?
  - Expected: `salary_bands_report.pdf`
  - Top retrieved: ['salary_bands_report.pdf', 'employee_handbook.pdf', 'return_to_office_policy.pdf']

- **Q:** When is payroll processed?
  - Expected: `company_guide:Payroll schedule`
  - Top retrieved: ['benefits_guide.pdf', 'onboarding_policy.pdf', 'employee_handbook.pdf']

- **Q:** What is the remote-work stipend?
  - Expected: `company_guide:Remote-work stipend`
  - Top retrieved: ['scanned_remote_work_addendum_2026.pdf', 'onboarding_policy.pdf', 'company_guide:Badge and Wi-Fi access']
