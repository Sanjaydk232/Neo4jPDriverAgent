import asyncio
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

#Google ADK / GenAI imports
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.genai import types

#Loading env values
load_dotenv()

# Neo4j connection info
neo4j_uri  = os.getenv("NEO4J_URI", "bolt://localhost:7687")
neo4j_user = os.getenv("NEO4J_USER", "neo4j")
neo4j_pass = os.getenv("NEO4J_PASS", "aa11aa11!")
neo4j_db   = os.getenv("NEO4J_DB", "neo4j")

#Creating the driver
db_driver = GraphDatabase.driver(neo4j_uri, auth = (neo4j_user, neo4j_pass))

#Helps to open a session, run the Cypher query, and return the results
def run_query(cypher_query):
    session = None
    results = []
    try:
        session = db_driver.session(database = neo4j_db)
        query_result = session.run(cypher_query)

        for record in query_result:
            results.append(dict(record))

    except Exception as e:
        print("Error running Cypher:", e)

    finally:
        if session is not None:
            try:
                session.close()
            except Exception as close_err:
                print("Error closing session:", close_err)

    return results


# System prompt for the agent
system_prompt = """
    You are an assistant for an Amazon reviews Neo4j graph.
    
    Schema of my database:
    (Customer)-[:WROTE]->(Review)-[:REVIEWS]->(Product)
    
    Properties:
    Customer.customer_id (int)
    Review.review_id, star_rating, review_headline, review_body, review_date
    Product.product_id, product_title, product_category
    When the user asks a question that needs data from the graph:
    1) Produce a SINGLE VALID Cypher statement.
    2) Output ONLY that statement, wrapped between these exact tags:
        <cypher>YOUR CYPHER</cypher>
    
    Rules/Requierments:
    - No extra text outside the tags.
    - Use single quotes for string literals.
    - Prefer product_id over title matching.
    - Default to LIMIT 5 unless the user says otherwise.
    - If no Cypher is needed, just answer normally.
    
    Example:
    User: show top 5 Beauty products by review count
    
    Assistant:
    <cypher>
    MATCH (p:Product {product_category:'Beauty'})<-[:REVIEWS]-(r:Review)
    RETURN p.product_id AS product_id, p.product_title AS title, count(r) AS review_count
    ORDER BY review_count DESC
    LIMIT 5
    </cypher>
"""

#Extracts the Cypher query from agent output witin <cypher></cypher>
def pull_cypher(text):
    start_tag = "<cypher>"
    end_tag   = "</cypher>"

    if not text or start_tag not in text or end_tag not in text:
        return None

    try:
        start = text.index(start_tag) + len(start_tag)
        end   = text.index(end_tag)
        return text[start:end].strip()
    except Exception:
        return None


async def main():
    #Setting the agent up with the intructions and the AI model
    agent = Agent(
        model       = "gemini-1.5-flash",
        name        = "reviewsAgent",
        description = "Amazon reviews assistant",
        instruction = system_prompt,
    )

    #Memory services for session and artifacts
    session_store  = InMemorySessionService()
    artifact_store = InMemoryArtifactService()

    #Creating a session
    session = await session_store.create_session(
        state    = {},
        app_name = "reviewsAgent",
        user_id  = "USER"
    )

    #Runner to connect everything, the agent, session, ...
    runner = Runner(
        app_name        = "reviewsAgent",
        agent           = agent,
        artifact_service = artifact_store,
        session_service  = session_store,
    )

    #User Natural Language Questions
    questions = [
        "show top 5 Beauty products by review count",
        "latest 3 reviews for product B00992CF6W"
    ]

    #Looping through the user's questions
    for q in questions:
        print("\nUSER:", q)

        msg = types.Content(role = "user", parts = [types.Part(text = q)])
        responses = runner.run(session_id = session.id, user_id = "USER", new_message = msg)

        agent_output = ""
        for res in responses:
            if hasattr(res, "content") and hasattr(res.content, "parts"):
                for part in res.content.parts:
                    if hasattr(part, "text") and part.text:
                        agent_output += part.text

        cypher = pull_cypher(agent_output)

        if cypher is None:
            print("ASSISTANT:", (agent_output or "").strip())
            continue

        print("CYPHER:\n", cypher)
        try:
            rows = run_query(cypher)
            print("RESULTS:")
            if not rows:
                print("  (no rows)")
            else:
                for r in rows:
                    print(" ", r)
        except Exception as e:
            print("CYPHER FAILED:\n", cypher)
            print("ERROR:", e)

#Running the main loop
if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        try:
            db_driver.close()
        except Exception as e:
            print("Error closing driver:", e)
