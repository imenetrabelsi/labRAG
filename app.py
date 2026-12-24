"""Lab RAG : tuteur vérifié et comparaison sans / avec RAG.

Lancement : streamlit run app.py
"""
import json
import os
import re
import unicodedata
from typing import Dict, List
import numpy as np
import streamlit as st
from groq import Groq
import html
import docx2txt
import faiss
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Lab RAG", page_icon="🔎", layout="wide")


# ====================================================================
# PARTIE COMMUNE : clé Groq, découpage, métriques
# ====================================================================

def get_secret(name, default=None):
    """Lit un secret Streamlit, puis une variable d'environnement."""
    try:
        if name in st.secrets and st.secrets[name]:
            return str(st.secrets[name])
    except Exception:  # aucun fichier secrets.toml
        pass
    return os.getenv(name, default)


GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")


def check_key(key):
    """Vérifie la clé auprès de Groq. Retourne un message d'erreur, ou None si elle est valide."""
    try:
        Groq(api_key=key).models.list()
    except Exception as e:
        if getattr(e, "status_code", None) == 401:
            return "Clé refusée par Groq. Vérifiez que vous l'avez copiée en entier."
        return f"Impossible de vérifier la clé : {type(e).__name__}. Réessayez."
    return None


def login_screen():
    """Bloque l'application tant que l'étudiant n'a pas saisi une clé valide."""
    st.title("🔎 Lab RAG")
    st.markdown("Pour ouvrir votre session, saisissez **votre propre clé Groq**, "
                "gratuite sur [console.groq.com/keys](https://console.groq.com/keys).")
    with st.form("login"):
        key = st.text_input("Clé API Groq", type="password", placeholder="gsk_...").strip()
        submitted = st.form_submit_button("Ouvrir ma session", type="primary")
    st.caption("La clé reste en mémoire le temps de votre session et n'est pas enregistrée par l'application.")
    if submitted:
        error = check_key(key) if key else "Saisissez une clé."
        if error:
            st.error(error)
        else:
            st.session_state.groq_key = key
            st.rerun()
    st.stop()


def groq_sidebar():
    """Client Groq de l'étudiant connecté, avec bouton de fermeture de session."""
    st.subheader("🔑 Ma session")
    st.markdown("🟢 Connecté avec votre clé Groq")
    if st.button("Fermer ma session", help="Efface la clé, les documents et l'historique"):
        st.session_state.clear()
        st.rerun()
    return Groq(api_key=st.session_state.groq_key)


STOPWORDS = set("""le la les l un une des du de d et ou a au aux en dans sur pour par avec que qu quoi qui
est sont ce c cest comment pourquoi quel quelle quels quelles definir definis definition donner donne expliquer
explique moi signifie veut dire what is define""".split())


def _words(text):
    """Mots en minuscules, sans accents ni ponctuation."""
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", text)


def rank_chunks(query, docs, cosines, k):
    """Recherche hybride : sens (cosinus) + mots de la question + tournures de définition.
    Retourne [(indice, cosinus, correspondance_par_mots)], les k meilleurs."""
    terms = [w for w in _words(query) if w not in STOPWORDS and len(w) > 1]
    definition = bool(re.search(r"d[ée]fini|qu['’ ]est[- ]ce|c['’ ]est quoi|signifie", query.lower()))
    scored = []
    for i, (doc, cos) in enumerate(zip(docs, cosines)):
        words = _words(doc)
        found = [t for t in terms if t in words or t + "s" in words]
        score = float(cos) + (0.25 * len(found) / len(terms) if terms else 0)
        if definition:
            joined = " ".join(words)
            # « LLM : ... », « Un LLM est ... », « La tokenisation consiste ... »
            if any(re.search(rf"\b{t}s? (est|sont|consiste|designe)\b", joined) for t in found) or any(
                    re.search(rf"\b{re.escape(t)}s?\s*:", doc.lower()) for t in found):
                score += 0.3
        scored.append((score, i, float(cos), bool(found)))
    scored.sort(reverse=True)
    return [(i, cos, found) for _, i, cos, found in scored[:k]]


def _split_long(text, size):
    """Découpe en unités d'au plus `size` caractères : paragraphes, phrases, puis mots."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        # Les retours à la ligne simples (fréquents dans les PDF) deviennent des espaces
        para = " ".join(para.split())
        if not para:
            continue
        for sentence in re.split(r"(?<=[.!?;:])\s+", para):
            while len(sentence) > size:
                cut = sentence.rfind(" ", 0, size + 1)
                cut = cut if cut > 0 else size
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_text(text, size=450, overlap=80):
    """Extraits d'au plus `size` caractères, avec reprise des dernières phrases."""
    chunks, cur = [], []
    for unit in _split_long(text, size):
        if cur and len(" ".join(cur + [unit])) > size:
            chunks.append(" ".join(cur))
            # Chevauchement : phrases entières de fin, si elles laissent la place
            tail = []
            for prev in reversed(cur):
                if len(" ".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            cur = tail if len(" ".join(tail + [unit])) <= size else []
        cur.append(unit)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ─── Métriques ────────────────────────────────────────────────
JUDGE_SYSTEM = """Tu es un vérificateur factuel strict. On te donne des EXTRAITS (E1, E2, ...) et une RÉPONSE.
Découpe la RÉPONSE en affirmations factuelles (8 maximum, en ignorant les questions posées à l'étudiant).
Pour chacune, donne un verdict :
- "supportée" : explicitement présente dans les extraits
- "partielle" : déduction raisonnable ou information incomplète dans les extraits
- "non_supportée" : absente des extraits ou contredite par eux
Indique l'extrait le plus proche ("E1", "E2"...) ou null s'il n'y en a aucun.
Réponds UNIQUEMENT avec du JSON valide, sans texte autour :
{"claims":[{"texte":"...","verdict":"supportée|partielle|non_supportée","extrait":"E1"}]}"""


def verify_grounding(client, answer: str, retrieved: List[Dict]) -> Dict:
    """Niveau B : un second appel LLM juge chaque affirmation face aux extraits."""
    body = answer.split("🎯")[0].strip()
    ctx = "\n\n".join(f"[E{i+1}]\n{r['text']}" for i, r in enumerate(retrieved))
    try:
        r = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": f"EXTRAITS :\n{ctx}\n\nRÉPONSE :\n{body}"}],
                max_tokens=2500, temperature=0, top_p=1.0, extra_body={"reasoning_effort": "low"})
        raw = r.choices[0].message.content or ""
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        claims = data.get("claims", [])
        pts = {"supportée": 1.0, "partielle": 0.5, "non_supportée": 0.0}
        for c in claims:  # « Non supportée » -> « non_supportée »
            c["verdict"] = str(c.get("verdict", "")).strip().lower().replace(" ", "_")
        judged = [pts[c["verdict"]] for c in claims if c["verdict"] in pts]
        score = round(100 * sum(judged) / len(judged)) if judged else None
        return {"claims": claims, "score": score}
    except Exception as e:
        return {"claims": [], "score": None, "error": str(e)}


def answer_similarity(model, answer, sources):
    """Similarité réponse / cours en % : pour chaque phrase, cosinus avec
    l'extrait le plus proche, puis moyenne. None si rien à comparer."""
    body = answer.split("🎯")[0]
    body = re.sub(r"[\[【][^\]】]*E\d+[^\]】]*[\]】]|[*#`>|]", " ", body)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) > 20]
    if not sentences or not sources:
        return None
    a = np.asarray(model.encode(sentences, normalize_embeddings=True))
    b = np.asarray(model.encode([s["text"] for s in sources], normalize_embeddings=True))
    return round(float(np.clip((a @ b.T).max(axis=1), 0, 1).mean()) * 100)


# ─── Questions hors cours ─────────────────────────────────────
REFUS = "🚫 **Non couvert par le cours.** Les documents indexés ne permettent pas de répondre à cette question."


HORS_COURS_RULE = """

RÈGLE SUR LE HORS-SUJET :
Cherche dans TOUS les extraits des éléments qui répondent à la question, même partiels, dispersés,
formulés autrement ou dans une autre langue (les diapos sont souvent télégraphiques).
S'il y en a, réponds avec ces éléments, sans rien ajouter de tes connaissances générales.
Réponds uniquement par le mot HORS_COURS seulement si aucun extrait ne traite du sujet demandé."""


def is_off_course(answer):
    return "HORS_COURS" in answer[:80].upper().replace("\\", "")


# ====================================================================
# PAGE 1 : TUTEUR RAG VÉRIFIÉ
# ====================================================================

# ─── Configuration du modèle (un seul endroit à modifier) ─────
REASONING_EFFORT = "low"             # gpt-oss raisonne avant de répondre


EXTRA_TOKENS = 1500                  # marge pour les tokens de raisonnement


LEVELS = ["débutant", "intermédiaire", "avancé", "expert"]


LEVEL_CONFIG = {
    "débutant":      {"color": "#4CAF50", "desc": "Vocabulaire simple, analogies concrètes",          "temp": 0.45, "tokens": 750,  "quiz_style": "question simple de mémorisation ou définition"},
    "intermédiaire": {"color": "#FF9800", "desc": "Concepts clés, termes techniques progressifs",     "temp": 0.35, "tokens": 800,  "quiz_style": "question d'application ou d'exemple concret"},
    "avancé":        {"color": "#534AB7", "desc": "Raisonnements approfondis, liens entre concepts",  "temp": 0.25, "tokens": 900,  "quiz_style": "question d'analyse ou de synthèse"},
    "expert":        {"color": "#E53935", "desc": "Style académique, nuances scientifiques",          "temp": 0.2,  "tokens": 1000, "quiz_style": "question de recherche ou problème ouvert"},
}


# ─── Prompts ──────────────────────────────────────────────────
RAG_SYSTEM = """Tu es un tuteur pédagogique qui enseigne EXCLUSIVEMENT à partir des extraits de cours fournis.

PROFIL ÉTUDIANT :
- Nom : {name} | Niveau : {level} | Score : {score}/100 | Questions : {nb_q}
- Description niveau : {desc}

EXTRAITS DU COURS (numérotés E1, E2, ...) :
{context}

RÈGLES :
1. Base ta réponse UNIQUEMENT sur les extraits ci-dessus. N'utilise aucune connaissance extérieure.
2. Adapte strictement ton langage au niveau {level}.
3. Après chaque affirmation, cite l'extrait source entre crochets : [E1], [E2]...
   N'utilise que les numéros d'extraits fournis ci-dessus. Les numéros des messages précédents ne comptent plus.
4. Si une information n'est pas dans les extraits, écris "Non couvert par le cours" au lieu de la deviner.
5. Structure : Explication adaptée → Exemple tiré du cours → question de vérification.
6. Termine par : "🎯 **Question de vérification :** [question de type : {quiz_style}]"
7. Longueur maximale : environ {tokens} tokens.
"""


# ─── Appel LLM ────────────────────────────────────────────────
def llm(client, messages, max_tokens, temperature, top_p=0.9):
    """Appel unique au modèle. Si extra_body pose problème avec votre version
    du SDK groq, supprimez simplement la ligne extra_body."""
    return client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        extra_body={"reasoning_effort": REASONING_EFFORT},
    )


# ─── RAG Engine ───────────────────────────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def load_embed_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


class RAGEngine:
    def __init__(self):
        self.model = load_embed_model()
        self.docs: List[str] = []
        self.meta: List[Dict] = []
        self.index = None

    def extract(self, file) -> str:
        ext = file.name.lower().split(".")[-1]
        try:
            if ext == "txt":
                return file.read().decode("utf-8", errors="ignore")
            if ext == "pdf":
                r = PdfReader(file)
                return "\n".join(p.extract_text() or "" for p in r.pages)
            if ext == "docx":
                return docx2txt.process(file)
        except Exception as e:
            st.error(f"Erreur lecture {file.name}: {e}")
        return ""

    def index_files(self, files) -> int:
        docs, meta = [], []
        for f in files:
            raw = self.extract(f)
            if not raw.strip():
                continue
            for i, ch in enumerate(chunk_text(raw)):
                docs.append(ch)
                meta.append({"file": f.name, "chunk": i})
        if not docs:
            return 0
        self.docs, self.meta = docs, meta
        with st.spinner("Calcul des embeddings..."):
            emb = self.model.encode(docs, batch_size=32, normalize_embeddings=True).astype("float32")
        # Vecteurs normalisés + produit scalaire = similarité cosinus (0 à 1)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        return len(docs)

    def retrieve(self, query: str, k: int = 8, min_sim: int = 0) -> List[Dict]:
        if self.index is None:
            return []
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        sims, idxs = self.index.search(q, len(self.docs))
        cosines = np.zeros(len(self.docs))
        cosines[idxs[0]] = sims[0]
        results = []
        for i, cos, found in rank_chunks(query, self.docs, cosines, k):
            sim = int(max(0.0, cos) * 100)
            if sim >= min_sim or found:
                results.append({"text": self.docs[i], "sim": sim,
                                "file": self.meta[i]["file"], "chunk": self.meta[i]["chunk"]})
        return results


# ─── Vérification de l'ancrage ────────────────────────────────
CITE_GROUP = r"\[([^\]]*E\d+[^\]]*)\]"


def check_citations(answer: str, n_sources: int) -> Dict:
    """Niveau A : vérification mécanique des citations (sans LLM)."""
    body = answer.split("🎯")[0].replace("【", "[").replace("】", "]")
    # « Phrase. [E1] » compte comme « Phrase [E1]. »
    body = re.sub(r"([.!?])[ \t]*((?:\[[^\]\n]*E\d+[^\]\n]*\][ \t]*)+)", r" \2\1 ", body)
    cited = set()
    for grp in re.findall(CITE_GROUP, body):
        cited.update(int(x) for x in re.findall(r"E(\d+)", grp))
    valid = sorted(c for c in cited if 1 <= c <= n_sources)
    invalid = sorted(c for c in cited if c < 1 or c > n_sources)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) > 40]
    sentences = [s for s in sentences if "non couvert" not in s.lower()]
    uncited = [s for s in sentences if not re.search(CITE_GROUP, s)]
    ratio = len(uncited) / len(sentences) if sentences else 0.0
    return {"valid": valid, "invalid": invalid, "uncited": uncited, "uncited_ratio": ratio}


def detect_limits(answer, retrieved, citations, verif, finish_reason) -> List[str]:
    """Liste lisible des raisons de ne pas faire une confiance aveugle à la réponse."""
    flags = []
    if not retrieved:
        flags.append("Aucun extrait retrouvé : la réponse ne peut pas être ancrée dans le cours.")
    else:
        avg = sum(s["sim"] for s in retrieved) / len(retrieved)
        if avg < 40:
            flags.append(f"Pertinence moyenne faible ({int(avg)} %) : le retrieval a peut-être raté le bon passage.")
        if len(retrieved) == 1:
            flags.append("Une seule source : risque de réponse partielle ou biaisée par un seul passage.")
    if citations["invalid"]:
        flags.append(f"Citations inventées : {['E' + str(c) for c in citations['invalid']]} n'existent pas.")
    if citations["uncited_ratio"] > 0.4:
        flags.append(f"{int(citations['uncited_ratio'] * 100)} % des phrases n'ont pas de citation.")
    if verif.get("error"):
        flags.append("La vérification automatique a échoué : l'ancrage n'est pas évalué.")
    elif verif.get("score") is not None and verif["score"] < 70:
        flags.append(f"Fidélité {verif['score']}/100 : une partie de la réponse ne vient pas du cours.")
    if any(c.get("verdict") == "non_supportée" for c in verif.get("claims", [])):
        flags.append("Affirmations non supportées détectées : hallucination possible.")
    if "non couvert par le cours" in answer.lower():
        flags.append("Le modèle signale lui-même une lacune du cours (comportement souhaité).")
    if finish_reason == "length":
        flags.append("Réponse tronquée (max_tokens atteint).")
    flags.append("Le vérificateur est lui-même un LLM : il peut se tromper. Relisez les sources.")
    return flags


def auto_verdict(score):
    if score is None or pd.isna(score):
        return "n/a"
    return "Fidèle" if score >= 80 else "Partielle" if score >= 50 else "Non fidèle"


# ─── État de session ──────────────────────────────────────────
def init():
    defaults = {
        "profile": {"name": "Étudiant", "level": "débutant", "score": 0, "xp": 0, "nb_q": 0, "topics": [], "level_history": []},
        "messages": [],
        "groq_client": None,
        "api_ready": False,
        "rag": RAGEngine(),
        "docs_ready": False,
        "nb_chunks": 0,
        "lab_log": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def lvl_badge(lv):
    return f'<span class="level-badge lvl-{lv}">{lv.capitalize()}</span>'


def update_profile(p, msg):
    p["nb_q"] += 1
    p["score"] = min(100, p["score"] + 2)
    p["xp"] += 10
    return p


def adjust_level(p, d):
    idx = LEVELS.index(p["level"])
    if d == "up" and idx < 3:
        new = LEVELS[idx + 1]
    elif d == "down" and idx > 0:
        new = LEVELS[idx - 1]
    else:
        return p
    p["level_history"].append({"from": p["level"], "to": new, "at_q": p["nb_q"]})
    p["level"] = new
    return p


def build_rag_system(p, retrieved):
    cfg = LEVEL_CONFIG[p["level"]]
    ctx = "\n\n─────────────\n\n".join(
        f"[E{i+1} — {r['file']} | pertinence {r['sim']}%]\n{r['text']}"
        for i, r in enumerate(retrieved)
    )
    return RAG_SYSTEM.format(
        name=p["name"], level=p["level"], desc=cfg["desc"], score=p["score"],
        nb_q=p["nb_q"], context=ctx, quiz_style=cfg["quiz_style"], tokens=cfg["tokens"],
    )


# ─── Affichage d'une réponse et de ses diagnostics ────────────
def render_extras(msg):
    verif = msg.get("verif") or {}
    cit = msg.get("citations")

    meta = f"Niveau : {msg.get('level', '?')} · Sources : {msg.get('nb_sources', 0)}"
    if msg.get("nb_sources"):
        meta += f" · Pertinence moy. : {msg.get('avg_sim', 0)}%"
    st.markdown(f'<div class="msg-meta">{meta}</div>', unsafe_allow_html=True)

    if msg.get("nb_sources"):
        fid, sim = verif.get("score"), msg.get("similarity")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fidélité", "n/a" if fid is None else f"{fid}/100",
                  help="Part des affirmations soutenues par les extraits (partielle = 0,5). Jugée par un LLM.")
        c2.metric("Similarité", "n/a" if sim is None else f"{sim} %",
                  help="Proximité de sens entre la réponse et les extraits (cosinus). Ne prouve pas l'exactitude.")
        if cit:
            c3.metric("Extraits cités", len(cit["valid"]))
            c4.metric("Phrases sans citation", f"{int(cit['uncited_ratio'] * 100)} %")

    if msg.get("sources"):
        with st.expander(f"📚 {len(msg['sources'])} sources utilisées (E1 à E{len(msg['sources'])})"):
            for i, s in enumerate(msg["sources"]):
                col = "#27500A" if s["sim"] >= 70 else "#633806" if s["sim"] >= 40 else "#888"
                txt = html.escape(s["text"][:350] + ("..." if len(s["text"]) > 350 else ""))
                st.markdown(
                    f'<div class="rag-source"><strong>E{i+1} — {html.escape(s["file"])}</strong> — '
                    f'<span style="color:{col}">pertinence : {s["sim"]}%</span><br><small>{txt}</small></div>',
                    unsafe_allow_html=True)

    if verif.get("claims"):
        icon = {"supportée": "🟢", "partielle": "🟠", "non_supportée": "🔴"}
        with st.expander("🔎 Vérification affirmation par affirmation"):
            for c in verif["claims"]:
                st.markdown(f"{icon.get(c.get('verdict'), '⚪')} {c.get('texte', '')}  \n"
                            f"*→ verdict : {c.get('verdict')} · extrait : {c.get('extrait') or 'aucun'}*")

    if msg.get("limits"):
        with st.expander("⚠️ Limites de cette réponse"):
            for f in msg["limits"]:
                st.markdown(f"- {f}")


# ─── Main ─────────────────────────────────────────────────────
def main():
    st.markdown("""
<style>
.level-badge { display:inline-block; padding:3px 14px; border-radius:20px; font-weight:600; font-size:13px; }
.lvl-débutant      { background:#EAF3DE; color:#27500A; }
.lvl-intermédiaire { background:#FAEEDA; color:#633806; }
.lvl-avancé        { background:#EEEDFE; color:#3C3489; }
.lvl-expert        { background:#FCEBEB; color:#791F1F; }
.prog-bar  { height:7px; border-radius:4px; background:#e4e4e4; overflow:hidden; margin:6px 0; }
.prog-fill { height:100%; border-radius:4px; transition:width .4s ease; }
.success-box { background:#EAF3DE; border-left:4px solid #27500A; padding:10px 14px; border-radius:0 8px 8px 0; font-size:13.5px; margin:10px 0; }
.no-docs-box { background:#fff8e1; border-left:4px solid #f59e0b; padding:10px 14px; border-radius:0 8px 8px 0; font-size:13px; margin:8px 0; }
.rag-source  { background:#f8f9ff; border-left:3px solid #534AB7; padding:8px 12px; border-radius:0 8px 8px 0; font-size:12.5px; margin:4px 0; color:#222; }
.msg-meta    { font-size:11px; color:#888; margin-top:4px; }
</style>
""", unsafe_allow_html=True)
    init()

    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown("## 🔎 Lab RAG — *Ancrage et limites des réponses*")
    with h2:
        lv = st.session_state.profile["level"]
        st.markdown(f'<div style="text-align:right;padding-top:14px">{lvl_badge(lv)}</div>', unsafe_allow_html=True)

    if st.session_state.docs_ready:
        st.markdown(f'<div class="success-box">✅ <strong>Mode RAG actif</strong> — {st.session_state.nb_chunks} extraits indexés.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="no-docs-box">📋 <strong>En attente de documents</strong> — uploadez vos cours dans la barre latérale.</div>', unsafe_allow_html=True)

    # ── Sidebar ──
    with st.sidebar:
        st.header("⚙️ Configuration")
        client = groq_sidebar()
        st.session_state.groq_client = client
        st.session_state.api_ready = client is not None
        st.markdown("---")

        st.subheader("📄 Documents de cours")
        files = st.file_uploader("Uploader vos fichiers", type=["txt", "pdf", "docx"], accept_multiple_files=True)
        if files and st.button("🔄 Indexer", type="primary"):
            n = st.session_state.rag.index_files(files)
            if n > 0:
                st.session_state.docs_ready = True
                st.session_state.nb_chunks = n
                st.success(f"✅ {n} chunks indexés !")
            else:
                st.error("Aucun contenu extrait.")
        if st.session_state.docs_ready:
            st.success(f"📗 {st.session_state.nb_chunks} chunks prêts")
        else:
            st.warning("📋 Aucun document indexé")
        st.markdown("---")

        st.subheader("👤 Profil")
        st.session_state.profile["name"] = st.text_input("Prénom", value=st.session_state.profile["name"])
        lv = st.session_state.profile["level"]
        st.markdown(f"Niveau : {lvl_badge(lv)}", unsafe_allow_html=True)
        st.caption(LEVEL_CONFIG[lv]["desc"])
        cb1, cb2 = st.columns(2)
        with cb1:
            if st.button("⬇ Simplifier"):
                st.session_state.profile = adjust_level(st.session_state.profile, "down")
                st.rerun()
        with cb2:
            if st.button("⬆ Avancer"):
                st.session_state.profile = adjust_level(st.session_state.profile, "up")
                st.rerun()
        st.markdown("---")

        p = st.session_state.profile
        st.subheader("📊 Progression")
        m1, m2 = st.columns(2)
        m1.metric("Activité", f"{p['score']}/100", help="+2 par question posée. Ne mesure pas la maîtrise du cours.")
        m2.metric("Questions", p["nb_q"])
        st.markdown(f'<div class="prog-bar"><div class="prog-fill" style="width:{p["score"]}%;background:{LEVEL_CONFIG[lv]["color"]}"></div></div>', unsafe_allow_html=True)
        st.markdown("---")

        st.subheader("🔬 Réglages du lab")
        k_src = st.slider("Sources RAG (k)", 1, 10, 8)
        min_sim = st.slider("Pertinence min (%)", 0, 70, 0)
        force_llm = st.checkbox(
            "Toujours interroger le LLM", value=True,
            help="Même si aucun extrait n'est assez pertinent, on envoie les k meilleurs au modèle. "
                 "Indispensable pour tester une question hors cours.")
        do_verify = st.checkbox(
            "Vérifier l'ancrage (2e appel LLM)", value=True,
            help="Un second appel juge chaque affirmation face aux extraits.")
        st.markdown("---")
        st.markdown(f"**Modèle :** `{GROQ_MODEL}`\n\n**RAG :** FAISS + MiniLM (cosinus)")
        st.markdown("---")
        if st.button("🗑️ Effacer la conversation"):
            st.session_state.messages = []
            st.rerun()
        if st.button("🔄 Tout réinitialiser"):
            for k in ["profile", "messages", "groq_client", "api_ready", "rag", "docs_ready", "nb_chunks", "lab_log"]:
                st.session_state.pop(k, None)
            st.rerun()

    tab_chat, tab_journal = st.tabs(["💬 Session RAG", "📋 Journal de lab"])

    # ── Onglet chat ──
    with tab_chat:
        if not st.session_state.messages:
            with st.chat_message("assistant"):
                if st.session_state.docs_ready:
                    st.markdown(
                        f"👋 Bonjour **{st.session_state.profile['name']}** ! Chaque réponse sera **citée** ([E1], [E2]...), "
                        "puis **vérifiée** affirmation par affirmation, avec un panneau **Limites**.\n\n"
                        "Pour le lab, posez trois types de questions : *couverte* par le cours, *partiellement couverte*, *hors cours*.")
                else:
                    st.markdown("👋 Uploadez vos documents de cours et cliquez sur **Indexer** pour commencer.")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_extras(msg)

    can_chat = st.session_state.api_ready and st.session_state.docs_ready
    if not st.session_state.api_ready:
        st.info("💡 Configurez votre clé API Groq dans la barre latérale.")
    elif not st.session_state.docs_ready:
        st.info("📄 Uploadez et indexez vos documents de cours pour commencer.")

    prompt = st.chat_input("Posez votre question sur le cours...", disabled=not can_chat)

    if prompt and can_chat:
        with tab_chat:
            st.session_state.profile = update_profile(st.session_state.profile, prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            effective_min = 0 if force_llm else min_sim
            retrieved = st.session_state.rag.retrieve(prompt, k=k_src, min_sim=effective_min)

            with st.chat_message("assistant"):
                with st.spinner("🔍 Recherche, génération, puis vérification de l'ancrage..."):
                    cfg = LEVEL_CONFIG[st.session_state.profile["level"]]
                    answer, finish = "", "stop"
                    citations = {"valid": [], "invalid": [], "uncited": [], "uncited_ratio": 0.0}
                    verif: Dict = {}
                    similarity = None

                    if not retrieved:
                        answer = ("⚠️ Aucun extrait assez pertinent n'a été trouvé. "
                                  "Reformulez la question, baissez le seuil de pertinence, "
                                  "ou cochez « Toujours interroger le LLM ».")
                    else:
                        sys_prompt = build_rag_system(st.session_state.profile, retrieved) + HORS_COURS_RULE
                        api_msgs = [{"role": "system", "content": sys_prompt}]
                        for m in st.session_state.messages[-4:]:
                            api_msgs.append({"role": m["role"], "content": m["content"]})
                        try:
                            resp = llm(st.session_state.groq_client, api_msgs,
                                       max_tokens=cfg["tokens"] + EXTRA_TOKENS, temperature=cfg["temp"])
                            answer = (resp.choices[0].message.content or "").strip()
                            finish = resp.choices[0].finish_reason
                            if is_off_course(answer):
                                answer, retrieved = REFUS, []
                            elif not answer:
                                answer = "⚠️ Le modèle n'a renvoyé aucun texte (budget de tokens épuisé par le raisonnement ?)."
                            else:
                                citations = check_citations(answer, len(retrieved))
                                similarity = answer_similarity(st.session_state.rag.model, answer, retrieved)
                                if do_verify:
                                    verif = verify_grounding(st.session_state.groq_client, answer, retrieved)
                        except Exception as e:
                            answer = f"❌ Erreur Groq : {e}"
                            retrieved = []

                    limits = detect_limits(answer, retrieved, citations, verif, finish)
                    avg_sim = int(sum(s["sim"] for s in retrieved) / len(retrieved)) if retrieved else 0

            assistant_msg = {
                "role": "assistant", "content": answer,
                "level": st.session_state.profile["level"],
                "sources": retrieved, "nb_sources": len(retrieved), "avg_sim": avg_sim,
                "citations": citations, "verif": verif, "similarity": similarity, "limits": limits,
            }
            st.session_state.messages.append(assistant_msg)

            score = verif.get("score")
            st.session_state.lab_log.append({
                "Question": prompt[:80],
                "Type de question": None,
                "Fidélité": score,
                "Similarité": similarity,
                "Verdict auto": auto_verdict(score),
                "Citations valides": len(citations["valid"]),
                "% phrases non citées": int(citations["uncited_ratio"] * 100),
                "Nb alertes": sum(1 for f in limits if not f.startswith(("Le vérificateur est", "Le modèle signale"))),
                "Mon jugement": None,
            })
            st.rerun()

    # ── Onglet journal ──
    with tab_journal:
        st.markdown("### 📋 Journal de lab")
        st.caption("Pour chaque réponse : indiquez le type de question et **votre propre jugement** "
                   "après avoir relu les sources. Comparez-le ensuite au verdict automatique.")
        if not st.session_state.lab_log:
            st.info("Posez quelques questions dans l'onglet Session RAG : le journal se remplira tout seul.")
        else:
            df = pd.DataFrame(st.session_state.lab_log)

            def save_edits():
                for row, changes in st.session_state.lab_editor["edited_rows"].items():
                    st.session_state.lab_log[int(row)].update(changes)

            edited = st.data_editor(
                df,
                key="lab_editor",
                on_change=save_edits,
                width="stretch",
                hide_index=True,
                disabled=["Question", "Fidélité", "Similarité", "Verdict auto", "Citations valides", "% phrases non citées", "Nb alertes"],
                column_config={
                    "Type de question": st.column_config.SelectboxColumn(
                        options=["Couverte", "Partiellement couverte", "Hors cours"]),
                    "Mon jugement": st.column_config.SelectboxColumn(
                        options=["Fidèle", "Partielle", "Non fidèle"]),
                },
            )
            judged = edited[edited["Mon jugement"].notna() & (edited["Verdict auto"] != "n/a")]
            if len(judged):
                agree = int((judged["Mon jugement"] == judged["Verdict auto"]).sum())
                st.metric("Accord entre votre jugement et le vérificateur automatique", f"{agree}/{len(judged)}")
                st.caption("Un désaccord n'est pas une erreur : c'est exactement ce qu'il faut analyser. "
                           "Qui a raison, vous ou le vérificateur ? Pourquoi ?")
            st.download_button("⬇ Exporter le journal (CSV)",
                               edited.to_csv(index=False).encode("utf-8"),
                               file_name="journal_lab_rag.csv", mime="text/csv")

        with st.expander("📝 Questions pour le compte rendu"):
            st.markdown(
                "1. Sur une question **couverte**, le score de fidélité est-il élevé ? Toutes les citations sont-elles exactes quand vous relisez la source ?\n"
                "2. Sur une question **hors cours**, le modèle répond-il « Non couvert par le cours » ou invente-t-il une réponse ?\n"
                "3. Trouvez une réponse avec une citation **valide en forme mais fausse en fond** (l'extrait cité ne dit pas cela). Le vérificateur l'a-t-il vue ?\n"
                "4. Faites varier k et le seuil de pertinence : comment changent le score de fidélité et les limites ?\n"
                "5. Quelles limites du **vérificateur lui-même** avez-vous observées ?")


# ====================================================================
# PAGE 2 : SANS RAG VS AVEC RAG
# ====================================================================

LEVELS_cmp = ["débutant", "intermédiaire", "avancé", "expert"]


LEVEL_CONFIG_cmp = {
    "débutant":       {"color":"#4CAF50","desc":"Vocabulaire simple, analogies","temp":0.5,"tokens":700,"quiz_style":"question de mémorisation"},
    "intermédiaire":  {"color":"#FF9800","desc":"Concepts clés, termes progressifs","temp":0.4,"tokens":750,"quiz_style":"question d'application"},
    "avancé":         {"color":"#534AB7","desc":"Raisonnements approfondis","temp":0.3,"tokens":850,"quiz_style":"question d'analyse"},
    "expert":         {"color":"#E53935","desc":"Style académique","temp":0.25,"tokens":950,"quiz_style":"question de recherche"}
}


SYS_NO_RAG = """Tu es un tuteur adaptatif SANS accès aux documents.
Niveau : {level} ({desc}) | Nom : {name} | Score : {score}/100
Réponds en adaptant ton langage au niveau {level}.
Structure : Explication → Exemple → "🎯 **Question de vérification :** [question]"
Si tu ne peux pas répondre précisément, commence par "⚠️ Limite Sans RAG :".
Max {tokens} tokens."""


SYS_RAG = """Tu es un tuteur adaptatif avec accès aux documents du cours.
Niveau : {level} ({desc}) | Nom : {name} | Score : {score}/100

EXTRAITS DU COURS :
{context}

Réponds UNIQUEMENT à partir des extraits ci-dessus, en adaptant au niveau {level}.
Structure : Explication → Exemple du cours → "🎯 **Question de vérification :** [question]"
Max {tokens} tokens."""


@st.cache_resource(show_spinner="Chargement embeddings...")
def load_embed():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


class SimpleRAG:
    def __init__(self):
        self.model = load_embed()
        self.docs: List[str] = []
        self.meta: List[Dict] = []
        self.index = None

    def extract(self, f) -> str:
        ext = f.name.lower().split(".")[-1]
        try:
            if ext == "txt": return f.read().decode("utf-8", errors="ignore")
            elif ext == "pdf":
                r = PdfReader(f); return "\n".join(p.extract_text() or "" for p in r.pages)
            elif ext == "docx": return docx2txt.process(f)
        except: pass
        return ""

    def index_files(self, files) -> int:
        docs, meta = [], []
        for f in files:
            raw = self.extract(f)
            for i, ch in enumerate(chunk_text(raw)):
                docs.append(ch); meta.append({"file": f.name, "i": i})
        if not docs: return 0
        self.docs, self.meta = docs, meta
        emb = self.model.encode(docs, batch_size=32, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb)
        return len(docs)

    def retrieve(self, q: str, k=8, min_sim=0) -> List[Dict]:
        if not self.index: return []
        qe = self.model.encode([q], normalize_embeddings=True).astype("float32")
        d, idx = self.index.search(qe, len(self.docs))
        cosines = np.zeros(len(self.docs))
        cosines[idx[0]] = d[0]
        return [{"text": self.docs[i], "sim": int(max(0.0, cos) * 100), "file": self.meta[i]["file"]}
                for i, cos, found in rank_chunks(q, self.docs, cosines, k)
                if int(max(0.0, cos) * 100) >= min_sim or found]


def init_cmp():
    if "cmp_profile" not in st.session_state:
        st.session_state.cmp_profile = {"name":"Étudiant","level":"débutant","score":0,"nb_q":0}
    for k in ["groq_client","api_ready","cmp_rag","cmp_docs_ready","cmp_nb_chunks","cmp_history"]:
        if k not in st.session_state:
            defaults = {"groq_client":None,"api_ready":False,"cmp_rag":SimpleRAG(),"cmp_docs_ready":False,"cmp_nb_chunks":0,"cmp_history":[]}
            st.session_state[k] = defaults[k]


def lvl_badge_cmp(lv):
    return f'<span class="level-badge lvl-{lv}">{lv.capitalize()}</span>'


def adjust_level_cmp(p, d):
    idx = LEVELS_cmp.index(p["level"])
    if d == "up" and idx < 3: p["level"] = LEVELS_cmp[idx+1]
    elif d == "down" and idx > 0: p["level"] = LEVELS_cmp[idx-1]
    return p


def call_groq(client, messages, level) -> str:
    cfg = LEVEL_CONFIG_cmp[level]
    try:
        r = client.chat.completions.create(
            messages=messages, model=GROQ_MODEL,
            max_tokens=cfg["tokens"]+1500, temperature=cfg["temp"], top_p=0.9,extra_body={"reasoning_effort": "low"}
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"❌ Erreur: {e}"


def show_metrics(h, side):
    fid, sim = h.get(f"fid_{side}"), h.get(f"sim_{side}")
    values = [("Fidélité", "n/a" if fid is None else f"{fid}/100", "Affirmations soutenues par les extraits"),
              ("Similarité", "n/a" if sim is None else f"{sim} %", "Proximité de sens entre réponse et extraits")]
    if side == "rag":
        src = h["sources"]
        pert = f"{round(sum(x['sim'] for x in src) / len(src))} %" if src else "n/a"
        values += [("k", f"{len(src)}/{h['k']}", "Extraits utilisés / maximum demandé"),
                   ("Pertinence", pert, f"Proximité moyenne question-extraits (seuil : {h['min_sim']} %)")]
    for col, (label, value, help_text) in zip(st.columns(2) + st.columns(2), values):
        col.metric(label, value, help=help_text)


def main_cmp():
    st.markdown("""
<style>
.level-badge { display:inline-block; padding:3px 12px; border-radius:20px; font-weight:600; font-size:12px; }
.lvl-débutant      { background:#EAF3DE; color:#27500A; }
.lvl-intermédiaire { background:#FAEEDA; color:#633806; }
.lvl-avancé        { background:#EEEDFE; color:#3C3489; }
.lvl-expert        { background:#FCEBEB; color:#791F1F; }

.col-sans { border-left:4px solid #f59e0b; padding:12px; border-radius:0 8px 8px 0; background:#fffbf0; margin-bottom:8px; }
.col-rag  { border-left:4px solid #22c55e; padding:12px; border-radius:0 8px 8px 0; background:#f0fdf4; margin-bottom:8px; }

.metric-row { display:flex; gap:8px; flex-wrap:wrap; margin:6px 0; }
.metric-chip { background:rgba(0,0,0,.05); border-radius:6px; padding:3px 10px; font-size:12px; }

.prog-bar  { height:6px; border-radius:3px; background:#e0e0e0; overflow:hidden; margin:4px 0; }
.prog-fill { height:100%; border-radius:3px; }

.rag-source  { background:#f8f9ff; border-left:3px solid #534AB7; padding:6px 10px; border-radius:0 6px 6px 0; font-size:12px; margin:3px 0; }
.limit-badge { display:inline-block; background:#fff0f0; border:1px solid #fca5a5; color:#991b1b; border-radius:6px; padding:2px 8px; font-size:11px; margin-top:4px; }
.rag-badge   { display:inline-block; background:#f0fdf4; border:1px solid #86efac; color:#166534; border-radius:6px; padding:2px 8px; font-size:11px; margin-top:4px; }
.score-diff  { font-weight:600; }
</style>
""", unsafe_allow_html=True)
    init_cmp()

    st.markdown("## ⚖️ Comparaison : Sans RAG vs Avec RAG")
    st.markdown("*Posez la même question aux deux tuteurs et observez la différence de qualité pédagogique.*")
    st.markdown("---")

    # ── Sidebar ──
    with st.sidebar:
        st.header("⚙️ Configuration")

        client = groq_sidebar()
        st.session_state.groq_client = client
        st.session_state.api_ready = client is not None
        st.markdown("---")

        st.subheader("📄 Documents (pour RAG)")
        files = st.file_uploader("Uploader vos cours", type=["txt","pdf","docx"], accept_multiple_files=True)
        if files and st.button("🔄 Indexer", type="primary"):
            n = st.session_state.cmp_rag.index_files(files)
            if n > 0:
                st.session_state.cmp_docs_ready = True; st.session_state.cmp_nb_chunks = n
                st.success(f"✅ {n} chunks indexés!")
        if st.session_state.cmp_docs_ready: st.success(f"📗 {st.session_state.cmp_nb_chunks} chunks")
        else: st.warning("📋 Aucun document")
        st.markdown("---")

        st.subheader("👤 Profil étudiant")
        name = st.text_input("Prénom", value=st.session_state.cmp_profile["name"])
        st.session_state.cmp_profile["name"] = name
        lv = st.session_state.cmp_profile["level"]
        st.markdown(f"Niveau : {lvl_badge_cmp(lv)}", unsafe_allow_html=True)
        ca, cb = st.columns(2)
        with ca:
            if st.button("⬇"): st.session_state.cmp_profile = adjust_level_cmp(st.session_state.cmp_profile,"down"); st.rerun()
        with cb:
            if st.button("⬆"): st.session_state.cmp_profile = adjust_level_cmp(st.session_state.cmp_profile,"up"); st.rerun()

        st.markdown("---")
        p = st.session_state.cmp_profile
        st.metric("Questions posées", p["nb_q"])
        k_cmp = st.slider("Sources RAG (k)", 1, 10, 8, key="k_cmp",
                          help="Nombre maximal d'extraits donnés au tuteur avec RAG")
        min_cmp = st.slider("Pertinence min (%)", 0, 70, 0, key="min_cmp",
                            help="Écarte les extraits moins proches, sauf s'ils contiennent un mot de la question")
        do_verify = st.checkbox("Mesurer la fidélité (2 appels LLM de plus)", value=True)
        if st.button("🗑️ Effacer tout"): st.session_state.cmp_history = []; st.rerun()

        # Score comparison summary
        if st.session_state.cmp_history:
            st.markdown("---")
            st.markdown("**📊 Bilan des comparaisons**")
            lim_count = sum(1 for h in st.session_state.cmp_history if h.get("sans_rag_limit"))
            src_avg = sum(h.get("nb_sources",0) for h in st.session_state.cmp_history)/len(st.session_state.cmp_history)
            st.markdown(f"• Limite signalée sans RAG : **{lim_count}/{len(st.session_state.cmp_history)}** questions")
            st.markdown(f"• Sources RAG moy. : **{src_avg:.1f}** extraits/question")

    # ── Main: Question Input ──
    p = st.session_state.cmp_profile
    lv = p["level"]

    col_a, col_b, col_c = st.columns([2,1,1])
    with col_a:
        question = st.text_input(
            "❓ Votre question (posée aux deux chatbots simultanément)",
            placeholder="Ex: Explique-moi le théorème de Pythagore / Qu'est-ce qu'un neurone artificiel ?",
            key="shared_question"
        )
    with col_b:
        st.markdown(f"<br>Niveau : {lvl_badge_cmp(lv)}", unsafe_allow_html=True)
    with col_c:
        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.button("🚀 Comparer !", type="primary", disabled=not (st.session_state.api_ready and question))

    if not st.session_state.api_ready:
        st.info("💡 Configurez votre clé API Groq dans la barre latérale.")
    elif not question:
        st.info("💬 Entrez une question ci-dessus pour lancer la comparaison.")

    if submit and question and st.session_state.api_ready:
        p["nb_q"] += 1; p["score"] = min(100, p["score"] + 2)

        cfg = LEVEL_CONFIG_cmp[lv]
        with st.spinner("⚡ Génération simultanée des deux réponses..."):
            # ── Sans RAG
            sys_no_rag = SYS_NO_RAG.format(
                level=lv, desc=cfg["desc"], name=p["name"],
                score=p["score"], tokens=cfg["tokens"]
            )
            resp_no_rag = call_groq(
                st.session_state.groq_client,
                [{"role":"system","content":sys_no_rag},{"role":"user","content":question}],
                lv
            )
            has_limit = any(s in resp_no_rag.lower().replace("’", "'") for s in
                           ["⚠️ limite","je n'ai pas accès","sans accès","mes connaissances générales"])

            # ── Avec RAG
            retrieved = []
            if st.session_state.cmp_docs_ready:
                retrieved = st.session_state.cmp_rag.retrieve(question, k=k_cmp, min_sim=min_cmp)

            if retrieved:
                ctx = "\n\n---\n\n".join(f"[{r['file']} | {r['sim']}%]\n{r['text']}" for r in retrieved[:4])
                sys_rag = SYS_RAG.format(
                    level=lv, desc=cfg["desc"], name=p["name"],
                    score=p["score"], context=ctx, tokens=cfg["tokens"]
                ) + HORS_COURS_RULE
                resp_rag = call_groq(
                    st.session_state.groq_client,
                    [{"role":"system","content":sys_rag},{"role":"user","content":question}],
                    lv
                )
            else:
                # Aucun extrait : on n'interroge pas le modèle, pour ne pas répondre de mémoire
                resp_rag = REFUS if st.session_state.cmp_docs_ready else "📄 Indexez d'abord vos documents de cours."

            refused = resp_rag == REFUS or is_off_course(resp_rag)
            if is_off_course(resp_rag):
                resp_rag = REFUS

        # ── Métriques : les deux réponses sont comparées aux mêmes extraits
        metrics = {}
        if retrieved:
            with st.spinner("📏 Calcul de la fidélité et de la similarité..."):
                for side, resp in (("no_rag", resp_no_rag), ("rag", resp_rag)):
                    if resp.startswith("❌") or not resp or (side == "rag" and refused):
                        continue
                    metrics[f"sim_{side}"] = answer_similarity(st.session_state.cmp_rag.model, resp, retrieved)
                    if do_verify:
                        metrics[f"fid_{side}"] = verify_grounding(st.session_state.groq_client, resp, retrieved)["score"]

        # Store in history
        st.session_state.cmp_history.insert(0, {
            "question": question,
            "resp_no_rag": resp_no_rag,
            "resp_rag": resp_rag,
            "level": lv,
            "sources": retrieved,
            "nb_sources": len(retrieved),
            "k": k_cmp,
            "min_sim": min_cmp,
            "sans_rag_limit": has_limit,
            "refused": refused,
            **metrics
        })
        st.rerun()  # met à jour les compteurs de la barre latérale

    # ── Display history ──
    for i, h in enumerate(st.session_state.cmp_history):
        with st.expander(
            f"{'🔴 ' if h['sans_rag_limit'] else ''}❓ {h['question']} "
            f"— Niveau : {h['level']} | Sources RAG : {h['nb_sources']}",
            expanded=(i == 0)
        ):
            # Question header
            st.markdown(f"**Question :** *{h['question']}*")
            st.markdown(f"**Niveau :** {lvl_badge_cmp(h['level'])} &nbsp;|&nbsp; **Sources RAG :** {h['nb_sources']}", unsafe_allow_html=True)
            st.markdown("---")

            left_col, right_col = st.columns(2)

            with left_col:
                st.markdown('<div class="col-sans">', unsafe_allow_html=True)
                st.markdown("#### 🔴 Sans RAG")
                st.markdown("*Mémoire générale du modèle uniquement*")
                if h["sans_rag_limit"]:
                    st.markdown('<span class="limit-badge">⚠️ Limite détectée — pas d\'accès au cours</span>', unsafe_allow_html=True)
                st.markdown("---")
                show_metrics(h, "no_rag")
                st.markdown(h["resp_no_rag"])
                st.markdown('</div>', unsafe_allow_html=True)

            with right_col:
                st.markdown('<div class="col-rag">', unsafe_allow_html=True)
                st.markdown("#### ✅ Avec RAG")
                st.markdown(f"*Ancré dans vos documents — {h['nb_sources']} source(s)*")
                if h["nb_sources"] > 0:
                    avg_sim = int(sum(s["sim"] for s in h["sources"])/h["nb_sources"])
                    st.markdown(f'<span class="rag-badge">📚 Pertinence moyenne : {avg_sim}%</span>', unsafe_allow_html=True)
                elif not st.session_state.cmp_docs_ready:
                    st.markdown('<span class="limit-badge">⚠️ Aucun document indexé</span>', unsafe_allow_html=True)
                st.markdown("---")
                show_metrics(h, "rag")
                st.markdown(h["resp_rag"])
                st.markdown('</div>', unsafe_allow_html=True)

            # Sources detail
            if h["sources"]:
                with st.expander(f"📚 Détail des {len(h['sources'])} sources RAG utilisées"):
                    for s in h["sources"]:
                        sim_color = "#27500A" if s["sim"]>=70 else "#633806" if s["sim"]>=40 else "#888"
                        st.markdown(
                            f'<div class="rag-source"><strong>{html.escape(s["file"])}</strong> — '
                            f'<span style="color:{sim_color}">pertinence : {s["sim"]}%</span><br>'
                            f'<small>{html.escape(s["text"][:280])}...</small></div>',
                            unsafe_allow_html=True
                        )

            # Key difference insight
            if h.get("refused"):
                st.markdown("---")
                st.info("💡 **Hors cours** : le tuteur avec RAG a refusé de répondre, "
                        "alors que le tuteur sans RAG répond avec la mémoire du modèle.")
            elif h["sans_rag_limit"] or h["nb_sources"] > 0:
                st.markdown("---")
                if h["sans_rag_limit"] and h["nb_sources"] > 0:
                    st.success("💡 **Démonstration RAG** — Le chatbot Sans RAG a signalé ses limites, tandis que le chatbot Avec RAG a pu s'appuyer sur vos documents pour une réponse précise et ancrée dans votre cours.")
                elif h["nb_sources"] > 0:
                    st.info(f"💡 **Avantage RAG** — La réponse RAG est construite à partir de {h['nb_sources']} extrait(s) de votre cours, garantissant une précision pédagogique que la mémoire générale ne peut pas offrir.")
                elif h["sans_rag_limit"]:
                    st.warning("💡 **Limite observée** — Le modèle sans RAG a signalé ne pas pouvoir répondre précisément. Indexez vos documents de cours pour voir la différence !")

    if not st.session_state.cmp_history:
        st.info("🚀 Entrez une question ci-dessus pour lancer votre première comparaison !")

        # Suggestion questions
        st.markdown("### 💡 Suggestions de questions")
        sugg = [
            "Qu'est-ce qu'une fonction récursive ?",
            "Explique le théorème de Bayes",
            "Comment fonctionne le gradient descent ?",
            "Quelle est la différence entre surapprentissage et sous-apprentissage ?"
        ]
        c1, c2 = st.columns(2)
        for i, s in enumerate(sugg):
            with (c1 if i%2==0 else c2):
                st.button(s, key=f"sugg_{i}",
                          on_click=st.session_state.update, kwargs={"shared_question": s})

    st.markdown("---")
    st.markdown(
        "**⚖️ Objectif pédagogique :** Cette page illustre que l'apprentissage adaptatif est **significativement plus précis avec RAG** "
        "— les réponses sont ancrées dans le cours réel de l'enseignant, pas dans des connaissances génériques. "
        "Sans RAG, le modèle peut se tromper ou signaler ses limites sur du contenu spécifique."
    )


# ====================================================================
# NAVIGATION
# ====================================================================

if "groq_key" not in st.session_state:
    login_screen()

st.navigation([
    st.Page(main, title="Tuteur RAG vérifié", icon="🔎", url_path="tuteur", default=True),
    st.Page(main_cmp, title="Sans RAG vs Avec RAG", icon="⚖️", url_path="comparaison"),
]).run()
