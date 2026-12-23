import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer

dotenv.load_dotenv()


class chatbot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [
            {
                'role': 'system',
                'content': 'you are a helpful assistant before any response first greet your master Prafulla'
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return
        system_messages = [m for m in self.messages if m['role'] == "system"]
        other_messages = [m for m in self.messages if m['role'] != "system"]

        early_messages, last_messages = (
            other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    'role': 'system',
                            'content': 'Summarize these messages carefully , keeping the key facts and decision'

                }, *early_messages

            ],
        )
        summarized_message = {
            'role': 'system',
            'content': f'''This is a summary of five early messages:{
                response.choices[0].message.content
            }
'''
        }
        self.messages = [*system_messages, summarized_message, *last_messages]
        print("summarization was successful")

    # def trim_messsages(self, max_number=4):
    #     if len(self.messages) < max_number:
    #         return
    #     system_messages = [m for m in self.messages if m['role'] == "system"]
    #     other_messages = [m for m in self.messages if m['role'] != "system"]

    #     trimmed_messages = other_messages[-max_number:]

    #     self.messages = [*system_messages, *trimmed_messages]

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True,
            stream_options={"include_usage": True}
        )

        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()
        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })
        # self.trim_messsages()
        self.summarize_messages()

        return response_text


## Without the Stream##

        # response_text = response.choices[0].message.content
        # self.messages.append({
        #     'role': 'assistant',
        #     'content': response_text
        # })
        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens


    def chat(self):
        encoding = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')

        while True:
            self.iteration += 1
            user_input = input(
                'Ask something (Type q to terminate): ').strip().lower()
            if user_input == 'q':
                print("Good Luck Prafulla")
                print(self.messages)
                break
            token_count = (len(encoding.encode(user_input)))
            if (token_count > 10):
                print(f'{token_count} is more than the allowed token limit')
                continue
            if (self.total_tokens > 10000):
                print('unfortunately , you have exceeded the total token limit!')
                break

            self.bot(user_input)

    def report(self):
        print(f'Consumed tokens: {self.total_tokens}')
        print(f'$ {(self.input_tokens*0.05 + self.output_tokens*0.08)/1_000_000}')


def main():
    bot = chatbot()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()
