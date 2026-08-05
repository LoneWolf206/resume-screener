import gradio as gr
from resume_parser import extract_text_from_pdf
from scorer import score_resumes
from qa_engine import answer_resume_question

resume_store = {}  # filename -> extracted text

def process_resumes(jd_text, resume_files):
    global resume_store
    resume_store = {}

    for file in resume_files:
        text = extract_text_from_pdf(file.name)
        resume_store[file.name] = text

    filenames = list(resume_store.keys())
    texts = list(resume_store.values())

    ranked = score_resumes(jd_text, texts)

    output_lines = []
    for r in ranked:
        fname = filenames[r['resume_index']]
        output_lines.append(f"{fname} — Match Score: {r['score']:.3f}")

    return "\n".join(output_lines)
def ask_question(filename, question):
    if filename not in resume_store:
        return "Resume not found. Please process resumes first and use the exact filename shown in results."
    resume_text = resume_store[filename]
    return answer_resume_question(question, resume_text)

with gr.Blocks(title="AI Resume Screener") as app:
    gr.Markdown("# AI-Powered Resume Screener & Q&A")

    with gr.Tab("Score Resumes"):
        jd_input = gr.Textbox(label="Job Description", lines=8, placeholder="Paste the job description here...")
        resume_input = gr.File(label="Upload Resumes (PDF)", file_count="multiple", file_types=[".pdf"])
        score_btn = gr.Button("Score Resumes")
        score_output = gr.Textbox(label="Ranked Results", lines=10)
        score_btn.click(process_resumes, inputs=[jd_input, resume_input], outputs=score_output)

    with gr.Tab("Ask About a Resume"):
        filename_input = gr.Textbox(label="Resume filename (as shown in results)")
        question_input = gr.Textbox(label="Your question")
        ask_btn = gr.Button("Ask")
        answer_output = gr.Textbox(label="Answer", lines=5)
        ask_btn.click(ask_question, inputs=[filename_input, question_input], outputs=answer_output)

if __name__ == "__main__":
    app.launch()