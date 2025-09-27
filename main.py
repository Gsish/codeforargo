from models.structure import userquery
from typing import Union
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from datapipline import vectorization, pos
from llminferance.chatwithagent import runcode, agent, retriever, prompt, format_result, queryexecutiontool
from typing import List
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        
    allow_credentials=True,
    allow_methods=["*"],         
    allow_headers=["*"],         
)


@app.post("/upload")
async def process_files(files: List[UploadFile] = File(...)):
    results = []

    for file in files:
      
        file_path = f"uploads/{file.filename}"
        print(file_path)
        with open(file_path, "wb") as f:
            f.write(await file.read())

       
        vectorization.proccessnetcdf(file_path)
        print("vectorization done")
        df = pos.extract_ocean_data(file_path)
        print("df done")
        pos.insert_to_postgres(df)
        results.append({
            "filename": file.filename,
            "content_type": file.content_type
        })

    return {"files_received": results}

# Add this class for the query request
class QueryRequest(BaseModel):
    query: str


    
@app.post("/query")
def run_query(request: QueryRequest):
    try:
        query = request.query

        # 1. Retrieve context
        docs = retriever.invoke(query)
        context = "\n".join([doc.page_content for doc in docs])

        # 2. Generate SQL
        messages = prompt.format_prompt(context=context, query=query).to_messages()
        sql_query = agent.run(messages[-1].content)

        # Ensure agrodata is used
        if "agrodata" not in sql_query.lower():
            sql_query = f"SELECT * FROM agrodata WHERE TRUE -- fallback\n"

        print("Generated SQL:", sql_query)

        # 3. Execute SQL
        rows = queryexecutiontool.invoke(sql_query)

        # 4. Format visualization
        viz = format_result(query, rows)

        return {
            "sql": sql_query,
            "visualization": viz
        }

    except Exception as e:
        return {"error": f"Query processing failed: {str(e)}"}
