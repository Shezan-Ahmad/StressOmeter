from flask import Flask, request, jsonify, send_from_directory
import joblib, os, sqlite3, json
from datetime import datetime
import numpy as np
import pandas as pd

app = Flask(__name__, static_folder='.', static_url_path='')

MODEL_UNDER20 = None
MODEL_20PLUS = None
LABEL_ENCODER = None

under_candidates = ['model_under20.pkl', 'stress_prediction_model_under20.pkl', 'stress_model_under20.pkl']
plus_candidates = ['model_20plus.pkl', 'stress_model_20plus.pkl']

for fn in under_candidates:
    if os.path.exists(fn):
        try:
            MODEL_UNDER20 = joblib.load(fn)
            print('Loaded under-20 model from', fn)
            break
        except Exception as e:
            print('Failed loading', fn, e)

for fn in plus_candidates:
    if os.path.exists(fn):
        try:
            MODEL_20PLUS = joblib.load(fn)
            print('Loaded 20+ model from', fn)
            break
        except Exception as e:
            print('Failed loading', fn, e)

if os.path.exists('label_encoder_y.pkl'):
    try:
        LABEL_ENCODER = joblib.load('label_encoder_y.pkl')
        print('Loaded label encoder')
    except Exception as e:
        print('Failed label encoder', e)

DB = 'stress.db'

def init_db():
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT,
        age INTEGER,
        model_group TEXT,
        features TEXT,
        score REAL,
        label TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

def store_prediction(age, group, features_repr, score, label):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('INSERT INTO predictions (created_at, age, model_group, features, score, label) VALUES (?,?,?,?,?,?)',
              (datetime.utcnow().isoformat(), age, group, json.dumps(features_repr), score, label))
    conn.commit()
    conn.close()

def safe_float(x):
    try:
        return float(x)
    except:
        return None

def prepare_X(answers):
    arr = []
    for a in answers:
        if isinstance(a, str):
            s = a.strip()
            try:
                v = float(s)
                arr.append(v)
            except:
                # try to handle '0'/'1' strings
                try:
                    v = float(s.replace(',', ''))
                    arr.append(v)
                except:
                    arr.append(s)
        elif isinstance(a, (int, float)):
            arr.append(float(a))
        else:
            arr.append(a)
    all_num = all(isinstance(x, (int, float)) for x in arr)
    if all_num:
        return np.array(arr).reshape(1, -1)
    else:
        return pd.DataFrame([arr])

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    if not data:
        return jsonify({'error':'no json payload'}), 400
    age = data.get('age', None)
    answers = data.get('answers', None)
    features = data.get('features', None)
    if age is None:
        return jsonify({'error':'age is required'}), 400
    try:
        age_int = int(age)
    except:
        age_int = None

    X = None
    used_repr = None
    if isinstance(features, dict) and features:
        try:
            X = pd.DataFrame([features])
            used_repr = features
        except Exception as e:
            X = None

    if X is None:
        if not answers:
            return jsonify({'error':'answers required'}), 400
        try:
            X = prepare_X(answers)
            used_repr = answers
        except Exception as e:
            return jsonify({'error':'could not prepare features: '+str(e)}), 400

    model = MODEL_UNDER20 if (age_int is not None and age_int < 20) else MODEL_20PLUS
    group = 'under20' if (age_int is not None and age_int < 20) else '20plus'
    if model is None:
        return jsonify({'error':'No model loaded for this age group on server'}), 500

    try:
        if isinstance(X, pd.DataFrame):
            pred = model.predict(X)
        else:
            pred = model.predict(X)
    except Exception as e:
        return jsonify({'error':'model predict error: '+str(e)}), 500

    label = None
    score = None
    try:
        val = pred[0] if hasattr(pred, '__len__') else pred
        if LABEL_ENCODER is not None:
            try:
                label = LABEL_ENCODER.inverse_transform([val])[0]
            except Exception:
                try:
                    score = float(val)
                except:
                    label = str(val)
        else:
            try:
                score = float(val)
            except:
                label = str(val)
    except Exception as e:
        label = str(pred)

    try:
        store_prediction(age_int if age_int is not None else -1, group, used_repr, score, label)
    except Exception as e:
        print('DB store failed', e)

    return jsonify({'age': age_int, 'score': score, 'label': label, 'group': group})

@app.route('/api/history', methods=['GET'])
def history():
    limit = int(request.args.get('limit', 50))
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('SELECT id, created_at, age, model_group, features, score, label FROM predictions ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    out = []
    for r in rows:
        try:
            features = json.loads(r[4])
        except:
            features = r[4]
        out.append({'id': r[0], 'created_at': r[1], 'age': r[2], 'group': r[3], 'features': features, 'score': r[5], 'label': r[6]})
    return jsonify(out)

@app.route('/', defaults={'path': 'prediction-form.html'})
@app.route('/<path:path>')
def static_proxy(path):
    if os.path.exists(path):
        return send_from_directory('.', path)
    return send_from_directory('.', 'prediction-form.html')

if __name__ == '__main__':
    print('Models loaded: under20', MODEL_UNDER20 is not None, '20plus', MODEL_20PLUS is not None)
    app.run(host='0.0.0.0', port=5000, debug=True)
