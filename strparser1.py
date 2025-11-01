from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
topic=input()
llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-70B-Instruct",task="text-generation")
model=ChatHuggingFace(llm=llm)
prompt1=PromptTemplate(template="write a short notes on {topic}",input_variables=['topic'])
prompt2=PromptTemplate(template='write a 5 key points on the following text \n {text}',input_variables=['text'])
parser=StrOutputParser()
chain=prompt1 | model | parser | prompt2 |model | parser
res=chain.invoke({'topic':topic})
print(res)