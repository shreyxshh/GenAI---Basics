from dotenv import load_dotenv
load_dotenv()
from rich import print
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_classic.chains.llm import LLMChain
from langchain_classic.chains.sequential import SimpleSequentialChain


model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)
template1 = ChatPromptTemplate.from_template("give me a catchy " \
                    "company name that makes this {product}. Give answer in one word only.")
chain1 = LLMChain(llm=model, prompt=template1)

template2 = ChatPromptTemplate.from_template("give me a cool tagline for my company " \
                                "name {company_name}. Give me only one, the best tagline.")
chain2 = LLMChain(llm=model, prompt=template2)

main_chain = SimpleSequentialChain(chains=[chain1, chain2])
res = main_chain.run("Graphic Cards")
print(res)