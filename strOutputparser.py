from  langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-70B-Instruct",
                        task="text-generation")
model=ChatHuggingFace(llm=llm)
#1st prompt
prompt1=PromptTemplate(template="write a detailed summary on the above {topic}",
                       input_variables=['topic'])
prompt2=PromptTemplate(template="write the 5 main points on the following text \n {text}",
                       input_variables=['text'])
prompt3=prompt1.invoke({'topic':'cosmic radiation'})
res=model.invoke(prompt3)
prompt4=prompt2.invoke({'text':res.content})
res1=model.invoke(prompt4)
print(res1.content)