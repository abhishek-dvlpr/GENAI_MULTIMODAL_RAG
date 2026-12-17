import re

from generator.llm_client import LLMClient

CANNOT_ANSWER = "CANNOT_ANSWER"
SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def fill(template: str, **values) -> str:
    # Like str.format, but safe when the schema or SQL contains { or }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def extract_sql(reply: str):
    # Pull the query out of the LLM's reply; None means the model refused
    if CANNOT_ANSWER in reply:
        return None
    blocks = SQL_BLOCK.findall(reply)
    if blocks:
        sql = blocks[-1]                                           # last block = the final query
    else:
        m = re.search(r"\b(SELECT|WITH)\b.*", reply, re.DOTALL | re.IGNORECASE)
        sql = m.group(0) if m else ""                              # no block: take from SELECT onwards
    sql = sql.strip().rstrip(";").strip()
    return sql or None


class SQLGenerator:
    # Question -> SQL with the LLM; also repairs a failed query using its error message
    def __init__(self, schema_text: str, dialect: str = "sqlite", llm=None,
                 gen_path="prompts/sql_generate.txt", fix_path="prompts/sql_fix.txt"):
        self.schema = schema_text
        self.dialect = dialect
        self.llm = llm or LLMClient()                             # same Ollama client as Days 1-3
        with open(gen_path, encoding="utf-8") as f:
            self.gen_template = f.read()
        with open(fix_path, encoding="utf-8") as f:
            self.fix_template = f.read()

    def generate(self, question: str) -> dict:
        prompt = fill(self.gen_template, dialect=self.dialect, schema=self.schema, question=question)
        reply = self.llm.generate(prompt)
        return {"sql": extract_sql(reply), "raw": reply}         # raw kept for logging and debugging

    def fix(self, question: str, sql: str, error: str) -> dict:
        prompt = fill(self.fix_template, dialect=self.dialect, schema=self.schema,
                      question=question, sql=sql, error=error)
        reply = self.llm.generate(prompt)
        return {"sql": extract_sql(reply), "raw": reply}