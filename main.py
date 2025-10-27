from dotenv import load_dotenv
import os
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import AzureChatOpenAI
from langchain_tavily import TavilySearch
# from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

load_dotenv()

tools =[TavilySearch()]

llm= AzureChatOpenAI(
    azure_deployment="KW-INTERNAL-4O",  # or your deployment
    api_version="2025-01-01-preview",  # or your api version
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
) 

structured_llm=llm.with_structured_output(schema=AgentResponse)

react_prompt=hub.pull("hwchase17/react")



# output parser code

# output_parser=PydanticOutputParser(pydantic_object=AgentResponse)

# react_prompt_with_format_instructions=PromptTemplate(
#     template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
#     input_variables=["input","agent_scrathpad","tools","tool_names","format_instructions"]
# ).partial(format_instructions=output_parser.get_format_instructions())



agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt
)

agent_executor= AgentExecutor(agent=agent, tools=tools,verbose=True)

extract_output=RunnableLambda(lambda x: x["output"])

# output parser code
# parse_output=RunnableLambda(lambda x: output_parser.parse(x))

# output parser code
# chain=agent_executor | extract_output | parse_output

# with_structured_ouput method code
chain=agent_executor | extract_output | structured_llm

def main():
    result=chain.invoke(
        input={
            "input":"search for 3 job posting for AI engineer"
        } 
    )
    print(result)
    
if __name__ == "__main__":
    main()
