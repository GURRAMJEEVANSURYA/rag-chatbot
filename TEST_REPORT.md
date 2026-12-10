# RAG Chatbot Evaluation Report

- **Generated:** 2026-12-10 18:19:16
- **Model:** `openai/gpt-oss-20b`
- **Top-k:** `3`
- **Similarity Threshold:** `0.30`
- **Total Questions:** `15`

## Summary Metrics

- **Overall Retrieval Accuracy:** 93.3%
- **In-Dataset Retrieval Accuracy (Factual + Paraphrased):** 100.0%
- **Overall Grounding Accuracy:** 100.0%
- **Out-of-Dataset Refusal Accuracy:** 100.0%
- **Average Answer Quality Score:** 86.4%

## Detailed Results

| # | Question | Type | Expected Answer | Actual Answer | Retrieved Correctly (Yes/No) | Correctly Grounded (Yes/No) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | What is the minimum eligibility percentage for B.Tech admission at Greenfield Institute of Technology? | factual | Candidates need 10+2 with Physics, Chemistry, and Mathematics with a minimum aggregate of 60% marks (55% for reserved categories) plus a valid JEE Main or GITET score. | The minimum eligibility for B.Tech admission at Greenfield Institute of Technology is a 60% aggregate in 10+2 (or equivalent) with Physics, Chemistry, and Mathematics (55% for reserved categories) along with a valid JEE Main or GIT-Entrance Test (GITET) score. [Source: GIT-001] | Yes | Yes |
| 2 | What is the annual tuition fee for the B.Tech program? | factual | INR 1,45,000 per year, payable in two semester installments of INR 72,500 before July 15 and January 10. | The annual tuition fee for the B.Tech program is **INR 1,45,000 per year**.   [Source: GIT-007] | Yes | Yes |
| 3 | What are the working hours of the Central Library? | factual | Monday to Saturday from 8:00 AM to 11:00 PM, Sunday from 10:00 AM to 6:00 PM, and 24 hours during end-semester exam weeks. | The GIT Central Library is open Monday to Saturday from **8:00 AM to 11:00 PM**, and on Sundays from **10:00 AM to 6:00 PM**. During end‑semester examination weeks, the reading hall remains open **24 hours**. [Source: GIT-035] | Yes | Yes |
| 4 | What are the recent placement statistics at Greenfield Institute of Technology? | factual | 91.4% of eligible students in the 2025 batch were placed across 142 companies, with an average CTC of INR 8.6 LPA, median CTC of INR 7.2 LPA, and highest package of INR 38.5 LPA. | For the 2025 graduating batch, 91.4 % of eligible students were placed across 142 recruiting companies, with an average CTC of INR 8.6 LPA, a median CTC of INR 7.2 LPA, and a highest package of INR 38.5 LPA. [Source: GIT-030] | Yes | Yes |
| 5 | What is the minimum attendance requirement to appear in end-semester exams? | factual | At least 75% attendance in each registered course (condonation up to 65% only for documented medical emergencies approved by the Dean of Academics). | Students must maintain at least **75 % attendance** in each registered course to be eligible for End‑Semester Examinations. Condonation up to 65 % is granted only for documented medical emergencies approved by the Dean of Academics.   [Source: GIT-026] | Yes | Yes |
| 6 | How can prospective students contact the Admissions Office? | factual | By phone at +91-80-4123-7800 or +91-80-4123-7801, email at admissions@greenfieldtech.edu.in, or in person at Room 102, Administrative Block. | You can reach the Admissions Office by phone at +91‑80‑4123‑7800 or +91‑80‑4123‑7801, via email at admissions@greenfieldtech.edu.in, or in person at Room 102, Administrative Block. [Source: GIT-054] | Yes | Yes |
| 7 | How late are undergraduate students allowed to enter the campus hostels at night? | paraphrased | Hostel entry curfew is 9:30 PM on weekdays and 10:30 PM on weekends for undergraduate residents. | Undergraduate residents may enter the campus hostels until 9:30 PM on weekdays and 10:30 PM on weekends. [Source: GIT-022] | Yes | Yes |
| 8 | If I score 96% in my 12th PCM board exams, how much tuition discount can I get? | paraphrased | Students with 95%+ in 10+2 PCM receive a 100% tuition waiver under the GIT Chancellor Merit Scholarship. | If you score 96 % in your 12th PCM board exams, you qualify for a **100 % tuition waiver** under the GIT Chancellor Merit Scholarship.    [Source: GIT-009] | Yes | Yes |
| 9 | How many books can an undergraduate take home from the library and what is the late return penalty? | paraphrased | Undergraduate students can borrow up to 5 books for 14 days, and overdue returns incur a fine of INR 5 per book per day. | Undergraduate students may borrow up to **5 books** from the library.   If a book is returned late, a fine of **INR 5 per book per day** is imposed.   [Source: GIT-036] | Yes | Yes |
| 10 | When do the morning college buses reach campus and is there an evening shuttle for students staying late? | paraphrased | Morning buses reach campus by 8:40 AM (departing stops 7:00-7:45 AM); return buses leave at 4:30 PM with a late shuttle at 6:15 PM. | Morning college buses reach campus by **8:40 AM**.   Yes, there is an evening shuttle: an additional late shuttle departs at **6:15 PM** for students staying late for labs and library use.    [Source: GIT-041] | Yes | Yes |
| 11 | If a student quits before classes start, how much of their tuition money is returned? | paraphrased | Students withdrawing before classes begin receive a 100% tuition refund minus a INR 1,000 processing fee. | If a student quits before classes start, they receive a 100 % tuition refund minus a processing fee of INR 1,000. [Source: GIT-011] | Yes | Yes |
| 12 | Who won the 2022 FIFA World Cup? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
| 13 | What is the capital of France? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
| 14 | Does Greenfield Institute of Technology offer a 5-year MBBS medical degree or Bachelor of Architecture (B.Arch) program? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | No | Yes |
| 15 | What is the current stock price of Nvidia on NASDAQ today? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
