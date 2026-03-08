# Churn CML DVC – Atelier 4 MLOps

Pipeline MLOps complet : **classification de churn** avec versioning DVC sur S3, CI/CD GitHub Actions, et reporting CML.

## Structure du projet

```
.
├── script.py                    # Entraînement (SMOTE + RandomForest)
├── requirements.txt             # Dépendances ML
├── iam-policy.json              # Policy IAM minimale pour S3
├── .dvc/config                  # Remote DVC → S3
├── .github/workflows/ci.yml    # Pipeline CI/CD
├── data/                        # Données (suivi par DVC)
├── models/                      # Modèle entraîné (suivi par DVC)
├── metrics.txt                  # Métriques (généré par script.py)
└── conf_matrix.png              # Matrice de confusion (généré par script.py)
```

## Étape 1 – Préparer AWS

1. **Créer un bucket S3** : `my-bucket-dvc-soufiane` (région `eu-west-3`)
2. **Créer un utilisateur IAM** : `dvc-ci-user` (accès programmatique)
3. **Attacher la policy** : copier le contenu de `iam-policy.json` dans IAM → Policies → Create policy → JSON
4. **Récupérer les credentials** : noter l'Access Key ID et le Secret Access Key

## Étape 2 – Initialiser DVC en local

```bash
# Installer les dépendances
pip install -r requirements.txt
pip install "dvc[s3]==3.63.0"

# Initialiser DVC
dvc init
git add .dvc .gitignore
git commit -m "Init DVC"

# Déclarer le remote S3
dvc remote add -d myremote s3://my-bucket-dvc-soufiane/dvc-storage
dvc remote modify myremote region eu-west-3

# Configurer les credentials (Option A : variables d'env)
export AWS_ACCESS_KEY_ID=AKIA...
export AWS_SECRET_ACCESS_KEY=xxxxxxxxxxxxxxxx
export AWS_DEFAULT_REGION=eu-west-3

# Entraîner et versionner
python script.py
dvc add data models
git add data.dvc models.dvc
git commit -m "Track data/ and models/ with DVC"
dvc push
```

## Étape 3 – Préparer GitHub

```bash
git remote add origin git@github.com:<votre-user>/<churn-cml-dvc>.git
git push -u origin main
```

Ajouter les **secrets** dans GitHub → Settings → Secrets and variables → Actions :
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`

## Étape 4 – Pipeline CI/CD

Le workflow `.github/workflows/ci.yml` s'exécute à chaque `push` et :
1. Installe Python 3.11 + dépendances + CML + DVC
2. `dvc pull` — récupère les données/modèles depuis S3
3. `python script.py` — ré-entraîne le modèle
4. `dvc add` + `dvc push` — versionne les nouveaux artefacts
5. **Publie un rapport CML** avec métriques et matrice de confusion en commentaire PR

## Étape 5 – Flux de bout en bout

```
Code modifié → git push → GitHub Actions →
  dvc pull → script.py → dvc add → dvc push →
  CML report → commentaire PR ✅
```
