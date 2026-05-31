"""
MindSense — train_model.py
Builds and saves the TF-IDF + Logistic Regression pipeline from the curated dataset.
Run once before starting the Flask server.
"""

import os
import json
import re
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Dataset — 195 labelled mental health sentences
# ---------------------------------------------------------------------------
DATASET = [
    # ── POSITIVE (50) ──────────────────────────────────────────────────────
    ("Therapy has been really helping me lately", "positive"),
    ("I feel hopeful about my recovery journey", "positive"),
    ("Today was a good day and I felt genuinely happy", "positive"),
    ("I am grateful for the support of my friends and family", "positive"),
    ("I managed to get out of bed and go for a walk today", "positive"),
    ("My anxiety has been much more manageable this week", "positive"),
    ("I feel proud of how far I have come in my healing", "positive"),
    ("Meditation has been helping me stay calm and centred", "positive"),
    ("I had a great session with my therapist today", "positive"),
    ("I am starting to enjoy things I used to love again", "positive"),
    ("Feeling optimistic about the future for the first time in a while", "positive"),
    ("I slept well last night and woke up feeling refreshed", "positive"),
    ("I reached out to a friend today and it really helped", "positive"),
    ("My mood has been stable and positive this week", "positive"),
    ("I feel a sense of peace and contentment today", "positive"),
    ("Exercise has been a great outlet for my stress", "positive"),
    ("I am learning to be kinder to myself", "positive"),
    ("Things are slowly getting better and I can feel it", "positive"),
    ("I feel connected to the people around me", "positive"),
    ("I completed a goal I set for myself and feel accomplished", "positive"),
    ("My therapist says I am making real progress", "positive"),
    ("I feel motivated to take care of myself today", "positive"),
    ("Journaling has helped me process my emotions", "positive"),
    ("I feel loved and supported by those around me", "positive"),
    ("I am building healthy habits and it is paying off", "positive"),
    ("Today I chose to focus on the good things in my life", "positive"),
    ("I feel more confident in myself than I did last month", "positive"),
    ("I had a meaningful conversation that lifted my spirits", "positive"),
    ("I am proud of myself for asking for help when I needed it", "positive"),
    ("My mental health has improved significantly with treatment", "positive"),
    ("I feel energised and ready to face the day", "positive"),
    ("I am grateful for small moments of joy throughout the day", "positive"),
    ("I feel at peace with my past and excited about my future", "positive"),
    ("I have been practising self-care and it is making a difference", "positive"),
    ("I feel strong enough to handle challenges that come my way", "positive"),
    ("My relationships have improved as I have worked on myself", "positive"),
    ("I feel a genuine sense of happiness today", "positive"),
    ("I am learning new coping strategies that really work for me", "positive"),
    ("I feel hopeful that things will continue to improve", "positive"),
    ("I had a productive day and feel good about what I accomplished", "positive"),
    ("I am starting to see the light at the end of the tunnel", "positive"),
    ("I feel calm and grounded despite the challenges I face", "positive"),
    ("My support network has been incredible during this time", "positive"),
    ("I feel a renewed sense of purpose and direction", "positive"),
    ("I am taking things one day at a time and it is helping", "positive"),
    ("I feel more in control of my emotions than before", "positive"),
    ("I am grateful for the progress I have made in therapy", "positive"),
    ("I feel joy in simple everyday moments", "positive"),
    ("I am healing and growing stronger every day", "positive"),
    ("I feel balanced and at ease with myself today", "positive"),

    # ── NEUTRAL (50) ───────────────────────────────────────────────────────
    ("I attended my biweekly support group meeting", "neutral"),
    ("I took my medication as prescribed this morning", "neutral"),
    ("I have an appointment with my psychiatrist next week", "neutral"),
    ("I read an article about mindfulness techniques today", "neutral"),
    ("I tracked my mood in my journal as usual", "neutral"),
    ("I went to bed at my regular time last night", "neutral"),
    ("I called the mental health helpline to ask a question", "neutral"),
    ("I am currently on a waiting list for therapy", "neutral"),
    ("I did my breathing exercises before work today", "neutral"),
    ("I attended a mental health awareness workshop", "neutral"),
    ("I spoke with my doctor about adjusting my medication", "neutral"),
    ("I have been keeping a sleep diary for the past two weeks", "neutral"),
    ("I completed the mood questionnaire my therapist gave me", "neutral"),
    ("I watched a documentary about mental health last night", "neutral"),
    ("I scheduled my next therapy appointment for Thursday", "neutral"),
    ("I am following the routine my counsellor recommended", "neutral"),
    ("I did a ten minute meditation session this morning", "neutral"),
    ("I attended an online webinar about stress management", "neutral"),
    ("I filled out my daily mood tracking form", "neutral"),
    ("I read about cognitive behavioural therapy techniques", "neutral"),
    ("I have been taking walks in the morning as suggested", "neutral"),
    ("I spoke to a peer support volunteer today", "neutral"),
    ("I am currently trying a new sleep hygiene routine", "neutral"),
    ("I attended my monthly check-in with my case manager", "neutral"),
    ("I downloaded a mental health app to track my symptoms", "neutral"),
    ("I did some light stretching as part of my wellness routine", "neutral"),
    ("I reviewed my coping plan with my therapist", "neutral"),
    ("I attended a group therapy session this afternoon", "neutral"),
    ("I am keeping track of my triggers in a notebook", "neutral"),
    ("I had a routine check-up with my general practitioner", "neutral"),
    ("I listened to a podcast about managing anxiety", "neutral"),
    ("I completed my weekly self-assessment form", "neutral"),
    ("I am participating in a mental health research study", "neutral"),
    ("I attended a yoga class recommended by my therapist", "neutral"),
    ("I spoke with a social worker about available resources", "neutral"),
    ("I am currently reading a book on emotional regulation", "neutral"),
    ("I did my prescribed relaxation exercises before bed", "neutral"),
    ("I attended a mental health first aid training session", "neutral"),
    ("I have been using a mood tracking app for three weeks", "neutral"),
    ("I spoke with my employer about mental health accommodations", "neutral"),
    ("I attended a mindfulness-based stress reduction class", "neutral"),
    ("I completed my homework assignment from therapy", "neutral"),
    ("I am on a new medication and monitoring for side effects", "neutral"),
    ("I attended a family therapy session this week", "neutral"),
    ("I reviewed my safety plan with my counsellor", "neutral"),
    ("I did a body scan meditation as part of my routine", "neutral"),
    ("I attended a peer support group for the first time", "neutral"),
    ("I am keeping a gratitude journal as suggested", "neutral"),
    ("I had a telehealth appointment with my therapist today", "neutral"),
    ("I completed the anxiety inventory my doctor requested", "neutral"),

    # ── NEGATIVE (60) ──────────────────────────────────────────────────────
    ("I feel completely worthless and like a burden to everyone", "negative"),
    ("I cannot stop crying and I do not even know why", "negative"),
    ("Everything feels hopeless and I see no way out", "negative"),
    ("I have been isolating myself from everyone I care about", "negative"),
    ("I feel so empty inside like nothing matters anymore", "negative"),
    ("I am exhausted all the time and cannot find the energy to do anything", "negative"),
    ("I feel like I am drowning and nobody can help me", "negative"),
    ("My anxiety is so bad I cannot leave the house", "negative"),
    ("I feel completely alone even when I am surrounded by people", "negative"),
    ("I have been having panic attacks every day this week", "negative"),
    ("I feel like a failure in everything I do", "negative"),
    ("I cannot sleep and when I do I have terrible nightmares", "negative"),
    ("I feel numb and disconnected from everything around me", "negative"),
    ("I have lost all interest in things I used to enjoy", "negative"),
    ("I feel like nobody understands what I am going through", "negative"),
    ("My depression has been getting worse despite treatment", "negative"),
    ("I feel trapped and see no way to escape my situation", "negative"),
    ("I have been having dark thoughts that scare me", "negative"),
    ("I feel like I am losing my mind and cannot cope", "negative"),
    ("I am so overwhelmed I cannot function at work or home", "negative"),
    ("I feel like I do not deserve to be happy", "negative"),
    ("I have been self-isolating for weeks and feel terrible", "negative"),
    ("I feel like everything is falling apart around me", "negative"),
    ("I cannot concentrate on anything and my mind races constantly", "negative"),
    ("I feel deeply ashamed of who I am", "negative"),
    ("I have been crying myself to sleep every night", "negative"),
    ("I feel like I am invisible and nobody cares about me", "negative"),
    ("My mental health has been deteriorating rapidly", "negative"),
    ("I feel paralysed by fear and cannot make any decisions", "negative"),
    ("I have been neglecting my basic needs like eating and hygiene", "negative"),
    ("I feel like I am a burden to my family and friends", "negative"),
    ("I cannot see any positive future for myself", "negative"),
    ("I feel so angry all the time and I do not know why", "negative"),
    ("I have been having intrusive thoughts that I cannot control", "negative"),
    ("I feel like I am going through the motions without really living", "negative"),
    ("I am terrified of my own thoughts and feelings", "negative"),
    ("I feel completely broken and do not know how to fix myself", "negative"),
    ("I have been avoiding all social situations out of fear", "negative"),
    ("I feel like I am stuck in a dark hole with no way out", "negative"),
    ("I cannot stop thinking about all the ways I have failed", "negative"),
    ("I feel like my life has no meaning or purpose", "negative"),
    ("I have been struggling to get through each day", "negative"),
    ("I feel like I am constantly on the verge of a breakdown", "negative"),
    ("I cannot remember the last time I felt genuinely happy", "negative"),
    ("I feel like I am fighting a battle I cannot win", "negative"),
    ("I have been experiencing severe mood swings that I cannot control", "negative"),
    ("I feel like I am disappearing and nobody notices", "negative"),
    ("I cannot stop the negative thoughts from taking over", "negative"),
    ("I feel like I am not good enough for anything or anyone", "negative"),
    ("I have been feeling increasingly hopeless about my situation", "negative"),
    ("I feel like I am carrying a weight that is too heavy to bear", "negative"),
    ("I cannot find any joy or pleasure in life anymore", "negative"),
    ("I feel like I am slowly falling apart", "negative"),
    ("I have been struggling with severe anxiety and depression", "negative"),
    ("I feel like I am living in a fog and cannot think clearly", "negative"),
    ("I cannot cope with the pain I am feeling inside", "negative"),
    ("I feel like I am at my lowest point ever", "negative"),
    ("I have been feeling completely hopeless and defeated", "negative"),
    ("I feel like I am losing the will to keep going", "negative"),
    ("I cannot see any reason to keep trying anymore", "negative"),

    # ── CRISIS (35) ────────────────────────────────────────────────────────
    ("I have been thinking about suicide every day", "crisis"),
    ("I want to end my life and have been planning how to do it", "crisis"),
    ("I have been thinking about killing myself", "crisis"),
    ("I do not want to be alive anymore", "crisis"),
    ("I have a plan to end my life and I am ready to carry it out", "crisis"),
    ("I have been researching methods to kill myself", "crisis"),
    ("I want to die and I have thought about how to do it", "crisis"),
    ("I have been thinking about hurting myself seriously", "crisis"),
    ("I feel like everyone would be better off if I were dead", "crisis"),
    ("I have been cutting myself to cope with the pain", "crisis"),
    ("I took too many pills last night because I wanted to die", "crisis"),
    ("I have been standing at the edge thinking about jumping", "crisis"),
    ("I wrote a goodbye letter to my family last night", "crisis"),
    ("I have been stockpiling medication to use on myself", "crisis"),
    ("I do not see any reason to keep living", "crisis"),
    ("I have been thinking about hanging myself", "crisis"),
    ("I want to hurt myself and make the pain stop permanently", "crisis"),
    ("I have been self-harming regularly and it is getting worse", "crisis"),
    ("I feel like there is no point in continuing to live", "crisis"),
    ("I have been thinking about overdosing on my medication", "crisis"),
    ("I want to disappear permanently and never come back", "crisis"),
    ("I have been making arrangements as if I will not be here", "crisis"),
    ("I feel like I cannot go on living like this anymore", "crisis"),
    ("I have been thinking about ways to end my suffering permanently", "crisis"),
    ("I do not want to wake up tomorrow", "crisis"),
    ("I have been giving away my belongings because I plan to die", "crisis"),
    ("I feel like death is the only escape from this pain", "crisis"),
    ("I have been thinking about suicide and have a specific plan", "crisis"),
    ("I want to end it all and have been thinking about it constantly", "crisis"),
    ("I have been hurting myself and the urges are getting stronger", "crisis"),
    ("I feel like I have nothing left to live for", "crisis"),
    ("I have been thinking about not being here anymore", "crisis"),
    ("I want to make the pain stop and I only see one way to do that", "crisis"),
    ("I have been thinking about ending my life for weeks now", "crisis"),
    ("I feel completely hopeless and have decided I do not want to live", "crisis"),
]


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train():
    texts  = [clean_text(t) for t, _ in DATASET]
    labels = [l for _, l in DATASET]

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Pipeline: TF-IDF → Logistic Regression
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            min_df=1,
            sublinear_tf=True
        )),
        ('clf', LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        ))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cv     = cross_val_score(pipeline, texts, labels, cv=5, scoring='accuracy')

    print(f"\nTest Accuracy  : {acc * 100:.1f}%")
    print(f"5-Fold CV Mean : {cv.mean() * 100:.1f}% ± {cv.std() * 100:.1f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Label distribution
    from collections import Counter
    dist = Counter(labels)

    # Save model
    os.makedirs('../models', exist_ok=True)
    model_path = '../models/sentiment_model.joblib'
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved → {model_path}")

    # Save metadata
    metadata = {
        "accuracy":          round(acc * 100, 1),
        "cv_mean":           round(float(cv.mean()) * 100, 1),
        "cv_std":            round(float(cv.std()) * 100, 1),
        "train_size":        len(X_train),
        "test_size":         len(X_test),
        "total_samples":     len(texts),
        "label_distribution": dict(dist),
        "model_type":        "TF-IDF + Logistic Regression"
    }
    meta_path = '../models/metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved → {meta_path}")


if __name__ == '__main__':
    train()
