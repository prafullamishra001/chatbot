import dotenv
from sentence_transformers import SentenceTransformer, util
dotenv.load_dotenv()


model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()
        if similarity > closest_score:
            closest_index = index
            closest_score = similarity

    return sentences[closest_index]


def semantic(query, sentences):
    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    result = util.semantic_search(embeddings, query_embeddings, top_k=2)
    print(result)


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = 'i am feeling great today'
    closest_sentence = find_closest(query, sentences)
    print(closest_sentence)

    print(semantic(query, sentences))

#     embeddings = model.encode(sentences)
#     print(embeddings.shape)


if __name__ == '__main__':
    main()
