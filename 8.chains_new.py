from dotenv import load_dotenv
load_dotenv()
from rich import print
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)
parser = StrOutputParser()


prompt1 = ChatPromptTemplate.from_template(
    "What is a catchy company name for a business that makes {product}? Give ONLY the name in 2-3 words."
)
chain1  = prompt1 | model | parser

prompt2 = ChatPromptTemplate.from_template(
    "Write a punchy 1-line advertising slogan for a company named {company_name}."
)
chain2 = prompt2 | model | parser

#output1 -> input for second template
chain = ({'company_name':chain1} | chain2)

# for "invoke function" - normal functionality 
res = chain.invoke({'product' : 'chairs'})
print(res)

#for "batch function" - gives answer for a list of inputs 
prod_list = [
    {"product" : "chairs"},
    {"product" : "table"},
    {"product" : "spoon"},
]
chain = ({'company_name':chain1} | chain2)
batch_res = chain.batch(prod_list)
print(batch_res)

#for "stream function" - floods the tokens as they are predicted
prompt = ChatPromptTemplate.from_template("Generate me a 500 word essay based on {topic}.")
chain3 = prompt | model | parser 
ipt = input("Enter a topic to generate essay : ")
for chunk in chain3.stream({"topic" : ipt}):
    print(chunk,end="",flush=True)