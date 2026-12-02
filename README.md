## Ex 05 Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

## DATE : 01//11/2026

## NAME : JENOVIYA D

## REGISTRATION NO : 212225040151

### PROBLEM STATEMENT:
To develop an intelligent Named Entity Recognition (NER) system that automatically identifies and classifies important information from unstructured text. The system uses a pre-trained fine-tuned BART model to recognize entities such as Person (PER), Location (LOC), and Organization (ORG). The Gradio framework is used to create a simple user interface that allows users to enter text and view the identified entities along with their entity labels and confidence scores.


### DESIGN STEPS:

### STEP 1: Install and Import Required Libraries
- Install the required libraries such as Transformers, PyTorch, and Gradio.
- Import the necessary Python packages.
- Load the fine-tuned BART model and tokenizer.
- 
### STEP 2: Develop the NER Model
- Create a function to accept input text from the user.
- Pass the input text to the tokenizer.
- Use the BART model to predict named entities.
- Extract entity names, entity labels, and confidence scores.
- 
### STEP 3: Develop and Deploy Gradio Interface
- Create a Gradio interface with a text input and output section.
- Connect the NER prediction function to the interface.
- Launch the application.
- Enter sample sentences and verify the identified entities.
  
### PROGRAM:
~~~~

!pip install transformers torch gradio

# Import required libraries
import torch
import gradio as gr
from transformers import pipeline


model_name = "dslim/bert-base-NER"

ner = pipeline(
    "ner",
    model=model_name,
    aggregation_strategy="simple"
)


def extract_entities(text):

    if not text.strip():
        return "Please enter some text."

    results = ner(text)

    output = []

    for entity in results:
        output.append({
            "Entity": entity["word"],
            "Type": entity["entity_group"],
            "Confidence": round(entity["score"], 4)
        })

    if not output:
        return "No named entities found."

    return output


demo = gr.Interface(
    fn=extract_entities,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Enter your text here..."
    ),
    outputs=gr.JSON(label="Recognized Entities"),
    title="Named Entity Recognition System",
    description="Identify Person, Organization and Location entities from text."
)


demo.launch(share=True)
~~~~

### OUTPUT:
<img width="1507" height="1044" alt="Dark Gradio Named Entity Recognition Interface" src="https://github.com/user-attachments/assets/766f16e6-c522-4df0-a633-0da11b54a050" />

<img width="1563" height="1006" alt="Jenoviya NER Results in Gradio" src="https://github.com/user-attachments/assets/4ffc8ff3-cf12-4e5c-bebb-8c70c2be2c41" />

<img width="1557" height="1010" alt="Jenoviya NER Gradio Interface" src="https://github.com/user-attachments/assets/024231ab-cacb-465b-a13c-e5944c8bf5aa" />



### RESULT:
Thus, the Named Entity Recognition (NER) prototype was successfully designed and developed using the Hugging Face Transformers library and Gradio framework. The application identifies and classifies named entities such as Person, Location, and Organization from user-provided text and displays the results with confidence scores through an interactive interface.
