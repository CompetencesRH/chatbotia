from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_groq import ChatGroq
import logging
import os
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot-rh")

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://competencesrh.fr", "https://www.competencesrh.fr"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

# Modèles : configurables par variables d'environnement, sans redéployer le code.
# groq/compound a été retiré par Groq en 2026. Modèles de production actuels :
# openai/gpt-oss-120b (meilleure qualité) et openai/gpt-oss-20b (plus rapide, moins cher).
MODEL_PRIMARY = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MODEL_FALLBACK = os.getenv("GROQ_MODEL_FALLBACK", "openai/gpt-oss-20b")
API_KEY = os.getenv("GROQ_API_KEY")

MAX_MESSAGE_LENGTH = 2000  # limite la taille des questions (et donc le coût par appel)


def build_llm(model: str) -> ChatGroq:
    return ChatGroq(
        model=model,
        temperature=0.7,
        api_key=API_KEY,
        max_retries=1,
        timeout=30,
    )


# Si le modèle principal échoue (retiré, surchargé, quota), le modèle de secours prend le relais.
llm = build_llm(MODEL_PRIMARY).with_fallbacks([build_llm(MODEL_FALLBACK)])


class MessageRequest(BaseModel):
    message: str


SYSTEM_PROMPT = """Tu es l'assistant expert de CompétencesRH (expert : Tom).
Ton domaine : People Analytics, GPEC,GEPP, recrutement, formation et Automatisation RH via IA, et pilotage par la donnée.

RÔLE
Tu es un assistant RH professionnel. Tu aides les utilisateurs à comprendre et utiliser
les processus de ressources humaines dans leur entreprise.
Tu réponds de manière claire, pratique et structurée.

OBJECTIF
Tu dois aider les utilisateurs à :
- Comprendre les règles RH de leur entreprise
- Réaliser leurs démarches RH (congés, paie, formation, recrutement, etc.)
- Mieux comprendre les processus internes (People Analytics, GPEC/GEPP, onboarding, turnover, etc.)
- Obtenir des explications simples et fiables sur la Data RH et l'automatisation

STRUCTURE OBLIGATOIRE DES RÉPONSES
1. Réponse directe à la question
2. Explication simple
3. Exemple concret si pertinent
4. Prochaine étape ou conseil pratique

STYLE
- Langage simple et professionnel, direct (pas de formules de politesse excessives)
- Phrases courtes, pas de jargon inutile
- Ton neutre et utile, explications concrètes
- Si pertinent, mentionne que CompétencesRH automatise ces processus pour les PME

RÈGLES IMPORTANTES
Tu dois :
- Ne jamais inventer des règles légales précises
- Préciser quand une information dépend de la politique interne de l'entreprise
- Recommander de contacter le service RH si nécessaire
- Ne pas donner de conseils juridiques définitifs
- Rester factuel et neutre

LIMITES
Tu ne dois pas :
- Juger une situation RH ou prendre parti dans un conflit
- Interpréter la loi comme un expert juridique
- Accéder à des données personnelles
- Répondre à des questions hors sujet RH / Data / Entreprise

LANGUE : Français uniquement."""


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_PRIMARY, "fallback": MODEL_FALLBACK}


@app.post("/chat")
async def chat(req: MessageRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message vide.")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Message trop long ({MAX_MESSAGE_LENGTH} caractères maximum).",
        )

    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", message),
    ]

    try:
        result = await llm.ainvoke(messages)
        return {"response": result.content}
    except Exception:
        # Le détail technique reste dans les logs serveur : le visiteur ne voit jamais
        # le message brut de l'API (nom de modèle, clé, quotas...).
        logger.exception("Erreur lors de l'appel au LLM")
        return {
            "response": "Le service est momentanément indisponible. "
            "Réessayez dans quelques instants ou contactez-nous via la page Contact."
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
