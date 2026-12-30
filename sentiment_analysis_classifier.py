import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):

        self.classifier = pipeline(
            'zero-shot-classification', "typeform/distilbert-base-uncased-mnli")

    def sentiment_analysis(self, text):
        labels = ['positive', 'negative', 'neutral']
        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("The movie is bullshit")
    print(f'The sentiment of the text is {sentiment}')


if __name__ == '__main__':
    main()
