from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser,ResponseSchema
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from dotenv import load_dotenv
load_dotenv()
llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-70B-Instruct",task='text-generartion')
model=ChatHuggingFace(llm=llm)
class Person(BaseModel):
    facts:str=Field(description="give 3 facts about the topic")
parser=PydanticOutputParser(pydantic_object=Person)
template=PromptTemplate(template="give the facts on {topic} \n {fromat_instruction}",input_variables=['topic'],
                        partial_variables={'format_instruction':parser.get_format_instructions()})
prompt=template.invoke({'topic':'water'})
res=model.invoke(prompt)
final=parser.parse(res.content)
print(final)
