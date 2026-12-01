# Longitudinal Production Data Summary (`daily_auto_articles`)

- **Total Articles**: 60
- **Checker 1 Convergence Rate**: 90.00% (54/60)
- **Checker 2 Pass Rate**: 96.67% (58/60)
- **First-Pass Convergence (Iter=1)**: 30/60 (50.00%)

## Breakdown by Genre

| genre                       |   articles |   checker1_pass_rate |   checker2_pass_rate |   avg_revisions |   avg_checker2_score |   avg_seo_score |   avg_total_tokens |   avg_latency_s |
|:----------------------------|-----------:|---------------------:|---------------------:|----------------:|---------------------:|----------------:|-------------------:|----------------:|
| Budaya & Fakta Unik         |         13 |                1     |                1     |           1.615 |               94.846 |          97.333 |            25952.8 |         166.805 |
| Kuliner Nusantara           |         15 |                0.867 |                0.933 |           1.8   |               93.533 |          98.818 |            30272.5 |         186.809 |
| Sejarah & Misteri Lokal     |         17 |                0.824 |                0.941 |           1.765 |               94.294 |          97.714 |            24318.2 |         164.846 |
| Wisata & Destinasi (Travel) |         15 |                0.933 |                1     |           1.933 |               94.533 |          99.333 |            29440.9 |         243.675 |

## Breakdown by Model Pair

|                                                               |   articles |   checker1_pass |   checker1_pass_rate |   avg_revisions |   avg_total_tokens |   avg_latency_s |
|:--------------------------------------------------------------|-----------:|----------------:|---------------------:|----------------:|-------------------:|----------------:|
| ('cohere/command-a-plus-05-2026', 'groq/openai/gpt-oss-120b') |         14 |              13 |                0.929 |           1.643 |            22260.5 |         118.131 |
| ('cohere/command-a-plus-05-2026', 'groq/openai/gpt-oss-20b')  |          1 |               1 |                1     |           3     |            25409   |         126.47  |
| ('gemini/gemini-3.5-flash', 'cohere/command-a-plus-05-2026')  |         31 |              26 |                0.839 |           1.903 |            31006.8 |         245.827 |
| ('gemini/gemini-3.5-flash', 'groq/openai/gpt-oss-120b')       |         12 |              12 |                1     |           1.5   |            24266.1 |         144.865 |
| ('gemini/gemini-3.5-flash', 'groq/openai/gpt-oss-20b')        |          2 |               2 |                1     |           2     |            28518.5 |         144.395 |
