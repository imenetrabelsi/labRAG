# 🔎 Lab RAG : ancrage et limites des réponses

Application Streamlit à deux pages :

Deux pages dans un seul fichier, `app.py` : **Tuteur RAG vérifié** et **Sans RAG vs Avec RAG**.
Chaque page a son propre index de documents.

## Métriques

- **Fidélité** (0-100) : part des affirmations soutenues par les extraits (partielle = 0,5), jugée par un LLM.
- **Similarité** (%) : cosinus moyen entre chaque phrase de la réponse et l'extrait le plus proche. Ne prouve pas l'exactitude.
- **Pertinence** (%) : cosinus entre la question et un extrait.

## Installation locale

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Clé Groq

Clé gratuite sur https://console.groq.com. Copiez `.streamlit/secrets.toml.example` en `.streamlit/secrets.toml`
et renseignez `GROQ_API_KEY`. Une variable d'environnement fonctionne aussi.
Chacun peut saisir sa propre clé dans la barre latérale. **Ne versionnez jamais de clé.**

## Mettre sur GitHub

Créez un dépôt vide sur GitHub, puis dans ce dossier :

```bash
git init
git add .
git commit -m "Lab RAG"
git branch -M main
git remote add origin https://github.com/VOTRE_COMPTE/VOTRE_DEPOT.git
git push -u origin main
```

## Déployer sur Streamlit Community Cloud

1. https://share.streamlit.io → *Create app*.
2. Choisissez le dépôt, la branche `main` et le fichier `app.py`.
3. *Advanced settings* : Python 3.12, puis collez `GROQ_API_KEY = "gsk_..."` dans *Secrets*.
4. *Deploy*. La première installation est longue (`torch`).

Si la clé est dans les secrets d'une application publique, tous les visiteurs consomment votre quota.
