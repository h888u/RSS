All the requirements for the app are stored in the requirements.txt file, simply run
"install requirements.txt", NB: Later versions of langchain may encounter issues.  

To run the app, run the commands below:

ollama serve
python -m uvicorn main:app --reload

If the database is corrupted, delete it and run the newingest.py

DESCRIPTION OF MAIN FILES:

newingest.py- reads the documents stored in a specified folder, and splits them into chunks using a SentenceTransformer. It is then stored as an sql vector database (including the metadata).
Increasing the chunk size may increase the "quality" of the data in the vector database

main.py- Essentially functions as the backend pipeline. Communicates with Ollama model, frontend and the database.

.html- serves as the frontend. 


Ports: Ollama is exposed on 11434, uvicorn is exposed on 8000.

RSS_files folder contains the documents. opentext_ingest.py will be used to automatically
communicate and retrieve files from OpenText, still WIP. 

newingest.py needs to run only once to create the database. main.py will need to be run every time to start the application. 
Run main.py using: python -m uvicorn main:app --reload

