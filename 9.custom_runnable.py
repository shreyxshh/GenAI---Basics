from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import chain, RunnableLambda

template = ChatPromptTemplate.from_template(
    "Explain me this {topic} in few lines"
)
model = init_chat_model("groq:openai/gpt-oss-20b")
parser = StrOutputParser()

#creating a custom runnable - to convent to uppercase, using LangChain decorator "@chain"
@chain 
def make_uppercase(text : str ) -> str:
    """ A custom Python Function that turns AI Output into UpperCase"""
    return text.upper()

#creating another custom runnable - to count number of words, using LangChain funtion "RunnableLambda"
def count_words(text :str) -> str:
    """ A Custom Python Function that counts words"""
    words = len(text.split())
    return f"{text}\n[Total Words : {words}]"

word_counter_runnable = RunnableLambda(count_words)

chain = template | model | parser | make_uppercase | word_counter_runnable

res = chain.invoke({"topic" : "gaming"})
print(res)
