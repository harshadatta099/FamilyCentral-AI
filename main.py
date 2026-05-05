import os
import re
from dotenv import load_dotenv
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load environment variables
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MSSQL_CONNECTION_STRING = os.getenv("MSSQL_CONNECTION_STRING")

if not GOOGLE_API_KEY or not MSSQL_CONNECTION_STRING:
    print("Error: Please set GOOGLE_API_KEY and MSSQL_CONNECTION_STRING in your .env file.")
    print("You can copy .env.example to .env and fill in your details.")
    exit(1)

# Initialize the SQLAlchemy engine
try:
    # Use connection reuse and pooling strategies
    engine = create_engine(
        MSSQL_CONNECTION_STRING,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True
    )
    # Test connection
    with engine.connect() as connection:
        pass
    print("Successfully connected to the database.")
except Exception as e:
    print(f"Failed to connect to the database: {e}")
    exit(1)

# Initialize the SQLDatabase wrapper
print("Initializing SQLDatabase (bypassing full reflection for speed)...")
from sqlalchemy import MetaData, inspect

# Prevent Langchain from reflecting the entire database on startup
original_reflect = MetaData.reflect
MetaData.reflect = lambda *args, **kwargs: None

try:
    db = SQLDatabase(
        engine, 
        schema="dbo", 
        view_support=False, 
        sample_rows_in_table_info=0
    )
finally:
    MetaData.reflect = original_reflect

# Fetch just the table names (very fast)
inspector = inspect(engine)
all_table_names = inspector.get_table_names(schema="dbo")

# Inject the table names so the agent knows what tables exist
db._all_tables = set(all_table_names)
db._usable_tables = set(all_table_names)

# Hook into get_table_info for lazy reflection
original_get_table_info = db.get_table_info

def lazy_get_table_info(table_names=None):
    if table_names:
        # Check which tables haven't been reflected yet
        reflected_names = {t.name for t in db._metadata.tables.values()}
        # Only reflect valid tables that aren't already reflected
        tables_to_reflect = [t for t in table_names if t in all_table_names and t not in reflected_names]
        
        if tables_to_reflect:
            print(f"Lazy reflecting tables: {tables_to_reflect}")
            db._metadata.reflect(bind=engine, schema="dbo", only=tables_to_reflect)
    return original_get_table_info(table_names)

db.get_table_info = lazy_get_table_info
print("Initialized SQLDatabase with lazy loading.")

# Initialize the LLM (Gemini 2.5 Flash)
print("Initializing LLM...")
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Table selection prompt
table_selection_prompt = ChatPromptTemplate.from_template(
    "Given the following list of table names, identify the most relevant tables to answer the user's question.\n"
    "Return ONLY a comma-separated list of table names. No explanations or other text.\n\n"
    "Tables: {table_names}\n"
    "Question: {question}"
)

# 2. SQL generation prompt
sql_generation_prompt = ChatPromptTemplate.from_template(
    "You are a SQL expert. Given an input question, create a syntactically correct SQL Server query to run.\n"
    "DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.). Only SELECT statements are allowed.\n"
    "CRITICAL USER ISOLATION REQUIREMENT: You MUST strictly scope all database queries to the User ID: {user_id}. "
    "Every SQL query MUST include a WHERE clause (or appropriate JOINs) filtering by this User ID.\n\n"
    "Here is the schema of the relevant tables:\n{schema}\n\n"
    "Question: {question}\n"
    "SQL Query (return ONLY the SQL, no markdown formatting or explanations):"
)

# 3. Answer formatting prompt
answer_prompt = ChatPromptTemplate.from_template(
    "Given the user's question, the SQL query used, and the raw SQL result, write a natural language answer.\n\n"
    "Question: {question}\n"
    "SQL Query: {query}\n"
    "SQL Result: {result}\n"
    "Answer:"
)

app = FastAPI(title="Read-Only MSSQL Agent", description="An LLM agent for querying MSSQL databases safely.")

class QueryRequest(BaseModel):
    user_id: str
    query: str

class QueryResponse(BaseModel):
    answer: str

@app.post("/ask", response_model=QueryResponse)
async def ask_agent(request: QueryRequest):
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty.")
            
        question = request.query
        user_id = request.user_id
        
        # Step 1: Select Tables
        table_names_str = ", ".join(db._usable_tables)
        select_chain = table_selection_prompt | llm | StrOutputParser()
        selected_tables_csv = select_chain.invoke({
            "table_names": table_names_str,
            "question": question
        })
        
        # Clean up the LLM output (remove spaces, quotes, etc.)
        selected_tables = [t.strip() for t in selected_tables_csv.split(",") if t.strip() in db._usable_tables]
        
        if not selected_tables:
            return QueryResponse(answer="Could not determine the relevant tables to answer this question.")

        # Step 2: Get Schema and Generate SQL
        schema_info = db.get_table_info(selected_tables)
        sql_chain = sql_generation_prompt | llm | StrOutputParser()
        generated_sql = sql_chain.invoke({
            "user_id": user_id,
            "schema": schema_info,
            "question": question
        })
        
        # Clean up SQL string (remove markdown block if LLM added it)
        generated_sql = generated_sql.strip()
        if generated_sql.startswith("```sql"):
            generated_sql = generated_sql[6:-3].strip()
        elif generated_sql.startswith("```"):
            generated_sql = generated_sql[3:-3].strip()
            
        # Security Check
        forbidden_keywords = r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXEC|EXECUTE)\b"
        if re.search(forbidden_keywords, generated_sql, re.IGNORECASE):
             raise HTTPException(status_code=403, detail="Agent generated a blocked modifying query.")
            
        # Step 3: Run SQL against Database
        try:
            sql_result = db.run(generated_sql)
        except Exception as e:
            return QueryResponse(answer=f"Database query failed: {str(e)}")
            
        # Step 4: Format Answer
        answer_chain = answer_prompt | llm | StrOutputParser()
        final_answer = answer_chain.invoke({
            "question": question,
            "query": generated_sql,
            "result": sql_result
        })
        
        return QueryResponse(answer=final_answer)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
