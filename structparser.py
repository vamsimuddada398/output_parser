from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser,ResponseSchema
from dotenv import load_dotenv
load_dotenv()
llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-70B-Instruct",task='text-generartion')
model=ChatHuggingFace(llm=llm)
schema=[
    ResponseSchema(name='fact_1',description="fact_1 about the topic"),
    ResponseSchema(name='fact_2',description="fact_2 about the topic"),
    ResponseSchema(name='fact_3',description="fact_3 about the topic")
]
parser=StructuredOutputParser.from_response_schemas(schema)
prompt=PromptTemplate(template="give 3 facts about {topic} \n {format_instruction}",input_variables=['topic'],
                      partial_variables={'format_instruction':parser.get_format_instructions()})
temp=prompt.invoke({"topic":'human psychology'})
res=model.invoke(temp)
final=parser.parse(res.content)
print(final)
 #chain:
# chain=prompt | model | parser
# res1=chain.invoke({'topic':'human psychology'})
#print(res1)