import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")

def extract_flashcards(text):
    doc = nlp(text)
    cards = [{'term': ent.text, 'definition': ent.label_} for ent in doc.ents]
    return cards

if __name__ == "__main__":
    study_material = """
    Albert Einstein developed the theory of relativity. The capital of France is Paris.
    E=mc^2 is the famous energy-mass equation.
    """
    flashcards = extract_flashcards(study_material)
    df = pd.DataFrame(flashcards)
    print(df)
    df.to_csv("flashcards.csv", index=False)
