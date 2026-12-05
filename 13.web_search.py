from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from rich import print
load_dotenv()
from langchain_tavily import TavilySearch
import requests

#max result = no of website that the model can see while searching
web_search_tool = TavilySearch(max_results=2)

tools = [web_search_tool]
model = init_chat_model("groq:openai/gpt-oss-20b")
model_with_tools = model.bind_tools(tools)

#making dictionary to maintain all the tools available to model
tools_with_name = {}
for t in tools:
    tools_with_name[t.name] = t

print("Type 'exit' to quit")

while True:
    prompt = input("human : ")
    if prompt == 'exit':
        break

    #history maintainance
    messages = [SystemMessage(content= "You can now web search anything, but only search per query.")]
    messages.append(HumanMessage(content=prompt))
    ai_message = model_with_tools.invoke(messages)
    messages.append(ai_message)
    tool_call = ai_message.tool_calls

    for tool in tool_call:
        print("tool calling")
        tool_name = tool["name"]
        arguement = tool["args"]
        tool_ref = tools_with_name[tool_name]
        tool_output = tool_ref.invoke(arguement)
        print(f"tool output {tool_output}")
        messages.append(ToolMessage(content=tool_output,
                                    tool_call_id = tool['id']))

    #this will also work with normal "model"
    res = model_with_tools.invoke(messages) 
    messages.append(res)
    print(f"ai : {res.content}")