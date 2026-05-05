# ProductCrisisCopilot

## Minimal Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure DB in `.env`:

```bash
MYSQL_DB_HOST=localhost
MYSQL_DB_PORT=3306
MYSQL_DB_USER=root
MYSQL_DB_PWD=
MYSQL_DB_NAME=media_crawler
```

3. Optional: configure LLM API in `.env`:

```bash
LLM_ENABLED=true
LLM_API_KEY=your_api_key
LLM_BASE_URL=
LLM_MODEL=moonshot-v1-8k
LLM_REPORT_MODEL=moonshot-v1-8k
LLM_KEYWORD_MODEL=moonshot-v1-8k
LLM_TIMEOUT_SECONDS=180
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=1800
```

## Run Collection

```bash
python app.py --product 闪退 --platform all --start-date 2026-04-01 --end-date 2026-04-25 --limit-per-table 200
```

Default output:

`data/collected_comments.jsonl`

## Run Collection + V1 Report

Markdown:

```bash
python app.py --product 产品A --platform all --limit-per-table 100 --generate-report --report-format markdown
```

HTML:

```bash
python app.py --product 产品A --generate-report --report-format html --report-output report_engine/outputs/productA_report.html
```

Disable LLM and force local fallback:

```bash
python app.py --product 产品A --generate-report --no-use-llm
```
