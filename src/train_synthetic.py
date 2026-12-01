"""Train a separate synthetic pilot classifier from the repository root."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

p = argparse.ArgumentParser()
p.add_argument('--data', default='data/synthetic/synthetic_pilot.csv')
p.add_argument('--model', default='models/email_classifier_synthetic.pkl')
p.add_argument('--report', default='reports/synthetic_pilot_metrics.json')
a = p.parse_args()
model_path, report_path = Path(a.model), Path(a.report)
for path in (model_path, report_path):
    if path.exists():
        raise SystemExit(f'Refusing to overwrite {path}; choose a new output path.')
df = pd.read_csv(a.data)
required = ['text', 'label', 'template_id']
if not set(required).issubset(df.columns):
    raise ValueError(f'Required columns: {required}')
if df[required].isna().any().any() or set(df.label) != {0, 1}:
    raise ValueError('Missing required values or invalid labels')
if df.groupby('text').label.nunique().max() > 1:
    raise ValueError('Conflicting labels for duplicate text')
df = df.drop_duplicates('text').reset_index(drop=True)
if df.groupby('template_id').label.nunique().max() > 1:
    raise ValueError('Template families must have consistent labels')
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train, test = next(splitter.split(df.text, df.label, df.template_id))
assert not set(df.iloc[train].template_id) & set(df.iloc[test].template_id)
assert set(df.iloc[train].label) == set(df.iloc[test].label) == {0,1}
model = Pipeline([('tfidf', TfidfVectorizer(lowercase=True, strip_accents='unicode', ngram_range=(1,2), min_df=2, max_features=60000)), ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))])
model.fit(df.iloc[train].text, df.iloc[train].label)
y = df.iloc[test].label
pred = model.predict(df.iloc[test].text)
report = {'train_count':len(train), 'test_count':len(test), 'accuracy':accuracy_score(y,pred), 'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(), 'classification_report':classification_report(y,pred,labels=[0,1],target_names=['legitimate','malicious'],output_dict=True,zero_division=0), 'split':'template-grouped holdout; not real-world validation'}
for path in (model_path, report_path):
    path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model,model_path)
report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
print(f'Model saved to {model_path}')
