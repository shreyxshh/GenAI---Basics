from dotenv import load_dotenv
load_dotenv()
from rich import print
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

model = init_chat_model("groq:openai/gpt-oss-20b")

parser = StrOutputParser()
template1 = ChatPromptTemplate.from_template(
    "Explain me this {topic} to five year kid in short. In less then 50 words."
)
chain1 = template1 | model | parser

template2 = ChatPromptTemplate.from_template(
    "Explain me this {topic} who have an expert level knowledge.Keep the explanation under 50 words."
)

chain2 = template2 | model | parser 
parallel_chain = RunnableParallel(
    {
        "simple_explanation" : chain1,
        "expert_explanation" : chain2,
        "original_explanation" : RunnablePassthrough() #shows what input was sent
    }
)
result = parallel_chain.invoke({"topic":"cloud computing"})

print(result["original_explanation"])
print("-" * 60) 
print(result["simple_explanation"])
print("-" * 60)
print(result["expert_explanation"])