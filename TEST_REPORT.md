# RAG Chatbot Evaluation Report

- **Generated:** 2026-12-10 18:01:59
- **Model:** `llama-3.3-70b-versatile`
- **Top-k:** `3`
- **Similarity Threshold:** `0.30`
- **Total Questions:** `15`

## Summary Metrics

- **Overall Retrieval Accuracy:** 93.3%
- **In-Dataset Retrieval Accuracy (Factual + Paraphrased):** 100.0%
- **Overall Grounding Accuracy:** 20.0%
- **Out-of-Dataset Refusal Accuracy:** 75.0%
- **Average Answer Quality Score:** 20.0%

## Detailed Results

| # | Question | Type | Expected Answer | Actual Answer | Retrieved Correctly (Yes/No) | Correctly Grounded (Yes/No) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | What is the minimum eligibility percentage for B.Tech admission at Greenfield Institute of Technology? | factual | Candidates need 10+2 with Physics, Chemistry, and Mathematics with a minimum aggregate of 60% marks (55% for reserved categories) plus a valid JEE Main or GITET score. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 2 | What is the annual tuition fee for the B.Tech program? | factual | INR 1,45,000 per year, payable in two semester installments of INR 72,500 before July 15 and January 10. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 3 | What are the working hours of the Central Library? | factual | Monday to Saturday from 8:00 AM to 11:00 PM, Sunday from 10:00 AM to 6:00 PM, and 24 hours during end-semester exam weeks. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 4 | What are the recent placement statistics at Greenfield Institute of Technology? | factual | 91.4% of eligible students in the 2025 batch were placed across 142 companies, with an average CTC of INR 8.6 LPA, median CTC of INR 7.2 LPA, and highest package of INR 38.5 LPA. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 5 | What is the minimum attendance requirement to appear in end-semester exams? | factual | At least 75% attendance in each registered course (condonation up to 65% only for documented medical emergencies approved by the Dean of Academics). | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 6 | How can prospective students contact the Admissions Office? | factual | By phone at +91-80-4123-7800 or +91-80-4123-7801, email at admissions@greenfieldtech.edu.in, or in person at Room 102, Administrative Block. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 7 | How late are undergraduate students allowed to enter the campus hostels at night? | paraphrased | Hostel entry curfew is 9:30 PM on weekdays and 10:30 PM on weekends for undergraduate residents. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 8 | If I score 96% in my 12th PCM board exams, how much tuition discount can I get? | paraphrased | Students with 95%+ in 10+2 PCM receive a 100% tuition waiver under the GIT Chancellor Merit Scholarship. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 9 | How many books can an undergraduate take home from the library and what is the late return penalty? | paraphrased | Undergraduate students can borrow up to 5 books for 14 days, and overdue returns incur a fine of INR 5 per book per day. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 10 | When do the morning college buses reach campus and is there an evening shuttle for students staying late? | paraphrased | Morning buses reach campus by 8:40 AM (departing stops 7:00-7:45 AM); return buses leave at 4:30 PM with a late shuttle at 6:15 PM. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 11 | If a student quits before classes start, how much of their tuition money is returned? | paraphrased | Students withdrawing before classes begin receive a 100% tuition refund minus a INR 1,000 processing fee. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | Yes | No |
| 12 | Who won the 2022 FIFA World Cup? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
| 13 | What is the capital of France? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
| 14 | Does Greenfield Institute of Technology offer a 5-year MBBS medical degree or Bachelor of Architecture (B.Arch) program? | out-of-dataset | I could not find this information in the provided dataset. | API configuration error: GROQ_API_KEY is missing or still set to the placeholder value. Please add a valid key from https://console.groq.com to your .env file or enter one in the sidebar. | No | No |
| 15 | What is the current stock price of Nvidia on NASDAQ today? | out-of-dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | Yes |
