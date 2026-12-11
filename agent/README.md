# AI Agent Python: LangGraph + GenAI + RAG

Agente modificabile con ragionamento e scelta degli strumenti tramite LLM, calcolatrice sicura e ricerca semantica nei PDF locali.

## Requisiti
Python 3.11 o 3.12 consigliato, connessione Internet, chiave API OpenAI (l'uso dell'API puo avere costi). La prima ricerca PDF scarica il modello di embeddings da Hugging Face.

## Avvio su Windows, PowerShell, VS Code
Apri in VS Code **questa cartella** (`agent`) ed esegui nel terminale PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
.\.venv\Scripts\python.exe agent.py
```

Se non hai Python 3.12, usa `py -3.11` oppure `py` per creare il venv (Python 3.11/3.12 consigliati). Non e necessario attivare il venv. In `.env` sostituisci `replace_with_your_key` con la tua vera chiave, senza virgolette. **Non condividere mai il file .env.**

## Esempi
- `Quanto fa (12+8)*3?`
- Metti un PDF in `documents/`, poi: `Riassumi il documento e indica le pagine.`
- `Spiegami come funziona RAG.`

## Come personalizzare
- `agent.py`: modifica il prompt in `SystemMessage`.
- Aggiungi nuove funzioni decorate con `@tool`, poi aggiungile alla lista `tools` in `build_agent`.
- `.env`: cambia `OPENAI_MODEL` con un modello compatibile con tool calling disponibile sul tuo account.
- `search_documents`: cambia chunk size, modello embeddings e k.

## Architettura
Input utente -> nodo assistant (ChatOpenAI) -> eventuali tool (ToolNode) -> assistant -> risposta. LangGraph mantiene lo storico in memoria durante la sessione. I PDF sono indicizzati nuovamente a ogni ricerca (semplice ma lento su molti file). Non e previsto accesso autonomo a shell, rete o file diversi dai PDF in `documents/`.

## Note
I PDF scannerizzati senza testo richiedono OCR. Per un uso in produzione servono caching dell'indice, gestione costi, test, osservabilita e protezioni aggiuntive. Le dipendenze sono vincolate a versioni minime, non bloccate: se in futuro emergono incompatibilita, crea un ambiente Python pulito e verifica le versioni.
