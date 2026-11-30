from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from langchain.chat_models import init_chat_model

model = init_chat_model("groq:openai/gpt-oss-20b")

#creating a prompt template for the input
template = ChatPromptTemplate([
    SystemMessage(content="you are a funny chatbot, you have to answer in fun way because use iq is low"),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

#chat history
#since the systemprompt is used in template there's no need for it to be in history

history = []

print("Type 'exit' to quit!")

#this keeps the model active
while True:
    prompt = input("human : ")
    history.append(HumanMessage(content=prompt))
    if prompt == "exit":
        break

    formatted_prompt = template.invoke({
        "history" : history,
        "question" : prompt 
    })

    res = model.invoke(formatted_prompt)
    print(f"ai : {res.content}")
    
    history.append(AIMessage(content=res.content))

print("-" * 60)
print("The history stored till now : ")
print(history)