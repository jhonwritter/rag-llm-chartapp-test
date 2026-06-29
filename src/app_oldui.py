import gradio as gr
from rag_chain import RAGPipeline
from config import Config
import logging
from typing import List, Tuple

# Professional CSS styling
custom_css = """

:root {
    --primary: #4f46e5;
    --primary-dark: #4338ca;
    --primary-light: #e0e7ff;
    --text: #1f2937;
    --text-light: #6b7280;
    --bg: #f9fafb;
    --bg-panel: #ffffff;
    --border: #e5e7eb;
    --success: #10b981;
}

.gradio-container {
    max-width: 900px !important;
    margin: 2rem auto !important;
    font-family: 'Inter', sans-serif;
    background: var(--bg) !important;
}

/* Header section with clean logo */
.header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.5rem;
    width: 100%;
}

.logo-container {
    display: flex;
    align-items: center;
}

/* Clean logo image without any buttons */
.logo-container img {
    width: 48px !important;
    height: 48px !important;
    border-radius: 50% !important;
    object-fit: cover !important;
    border: 2px solid var(--primary-light) !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Hide all logo image controls */
.logo-container .w-full {
    display: none !important;
}
.logo-container .fullscreen-button {
    display: none !important;
}
.logo-container .absolute {
    display: none !important;
}
.icon-button-wrapper{
 display: none !important;
}

.title-container {
    text-align: right;
}

.title {
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--text);
    margin: 0;
}

.description {
    font-size: 0.875rem;
    color: var(--text-light);
    margin: 0.25rem 0 0 0;
}

/* Rest of your existing CSS */
.chat-container {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    background: var(--bg-panel) !important;
}

.title {
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--text);
    margin: 0;
}

.description {
    font-size: 0.875rem;
    color: var(--text-light);
    margin: 0.25rem 0 0 0;
}

/* Chat interface */
.chat-container {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    background: var(--bg-panel) !important;
}

.chatbot {
    min-height: 500px;
    max-height: 65vh;
    border-radius: 12px !important;
}

/* Messages */
.user, .assistant {
    padding: 0.75rem 1rem !important;
    border-radius: 12px !important;
    line-height: 1.5 !important;
}

.user {
    background: var(--primary) !important;
    color: white !important;
    border-bottom-right-radius: 4px !important;
    margin-left: auto !important;
    max-width: 85% !important;
}

.assistant {
    background: var(--bg-panel) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-bottom-left-radius: 4px !important;
    margin-right: auto !important;
    max-width: 85% !important;
}

/* Input area */
.textbox {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    padding: 0.75rem 1rem !important;
}

.textbox:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px var(--primary-light) !important;
}

.submit-btn {
    background: var(--primary) !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 0.5rem 1.25rem !important;
}

.submit-btn:hover {
    background: var(--primary-dark) !important;
}

/* Examples */
.examples-container {
    margin-top: 1rem !important;
}

.example-btn {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
    margin: 0.25rem 0 !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    font-size: 0.875rem !important;
    text-align: left !important;
}

.example-btn:hover {
    background: var(--primary-light) !important;
    border-color: var(--primary) !important;
}

/* Controls */
.controls {
    display: flex;
    gap: 0.75rem;
    margin-top: 1rem;
    align-items: center;
}

.wiki-toggle {
    margin: 0 !important;
}

.wiki-toggle .label {
    font-size: 0.875rem !important;
    color: var(--text-light) !important;
}

/* Sources */
.sources {
    margin-top: 1rem;
    font-size: 0.875rem;
    color: var(--text-light);
    border-top: 1px dashed var(--border);
    padding-top: 0.5rem;
}

.source-item {
    margin: 0.25rem 0;
}
"""

class ChatbotUI:
    def __init__(self):
        self.rag = RAGPipeline()
        self.setup_interface()
    
    def respond(self, message: str, history: List[Tuple[str, str]], use_wikipedia: bool) -> str:
        try:
            answer, sources = self.rag.query(message, use_wikipedia=use_wikipedia)
            
            response = f"{answer}"
            
            if sources:
                response += "\n\n<div class='sources'>📚 Sources:"
                response += "\n".join(f"<div class='source-item'>• {src}</div>" for src in sources)
                response += "</div>"
            else:
                response += "\n\n<div class='sources'>No sources cited</div>"
            
            logging.info(f"Q: {message}\nA: {answer}")
            return response
        except Exception as e:
            logging.error(f"Error processing query: {e}")
            return "Sorry, I encountered an error processing your request."
    
    def setup_interface(self):
        with gr.Blocks(css=custom_css, theme=gr.themes.Default()) as demo:
            # Header with clean logo on left and title on right
            with gr.Row(elem_classes="header"):
                # Left side - logo (using Markdown to prevent extra controls)
                #with gr.Column(elem_classes="logo-container"):
                    # gr.Markdown(
                    #     """<img src="../assets/FCNCA.png" class="logo-image" alt="Logo">""",
                    #     elem_classes="logo-markdown"
                    # )
                    # gr.Markdown(
                    #     """
                    #     # Hi
                    #     ![](file/FCNCA.png)
                    #     """)
                    # gr.Markdown("![](file/FCNCA.png)")
                    # gr.Markdown("""![local img]("/file=FCNCA.png")""")
                    # gr.HTML("<img src='/file=FCNCA.png'>")   
                with gr.Column(elem_classes="logo-container"):
                    logo = gr.Image(
                        "assets/FCNCA.png",
                        show_label=False,
                        show_download_button=False,
                        show_share_button=False,
                        container=False,
                        elem_classes="logo-image",
                        interactive=False
                    )
                
                # Right side - title and description
                with gr.Column(elem_classes="title-container"):
                    gr.Markdown("## FCBInsight Chatbot", elem_classes="title")
                    gr.Markdown("Ask FCBInsight about your documents or general knowledge", 
                              elem_classes="description")
                    # gr.Markdown(
                    # """
                    # # Hi
                    # ![11](/file=FCNCA.png)
                    # """)
                    # gr.HTML("<img src='/file=FCNCA.png' />") # work
                    # gr.HTML("<img src='file=FCNCA.png' />") # work
            
            
            # Main chat interface
            chatbot = gr.Chatbot(
                elem_classes="chatbot",
                bubble_full_width=False,
                avatar_images=(
                    None,  # User avatar (default)
                    "assets/FCNCA.png"  # Bot avatar
                ),
                render_markdown=True,
                show_label=False
            )
            
            # Controls row
            with gr.Row(elem_classes="controls"):
                wiki_checkbox = gr.Checkbox(
                    label="Include Wikipedia results",
                    elem_classes="wiki-toggle",
                    interactive=True
                )
                
                clear_btn = gr.Button("Clear Chat", size="sm")
            
            # Input area
            msg = gr.Textbox(
                placeholder="Type your question here...",
                show_label=False,
                container=False,
                elem_classes="textbox",
                autofocus=True
            )
            
            submit_btn = gr.Button("Send", variant="primary", elem_classes="submit-btn")
            
            # Examples section
            with gr.Column(elem_classes="examples-container"):
                gr.Markdown("**Example Questions:**")
                with gr.Row():
                    example_btns = [
                        gr.Button("What is this document about?", size="sm", elem_classes="example-btn"),
                        gr.Button("How does the bank define ""Personal Information""?", size="sm", elem_classes="example-btn"),
                        gr.Button("How does First Citizens Bank collect my personal information?", size="sm", elem_classes="example-btn"),
                    ]
                with gr.Row():  
                    example_btns += [
                        gr.Button("Who is the author?", size="sm", elem_classes="example-btn"),
                        gr.Button("How long does the bank retain my personal information?", size="sm", elem_classes="example-btn"),
                        gr.Button("Explain quantum computing", size="sm", elem_classes="example-btn"),
                    ]
            
            # Interaction wiring
            msg.submit(
                self._wrap_response(),
                [chatbot, msg, wiki_checkbox],
                [chatbot, msg]
            )
            
            submit_btn.click(
                self._wrap_response(),
                [chatbot, msg, wiki_checkbox],
                [chatbot, msg]
            )
            
            clear_btn.click(
                lambda: None,
                None,
                chatbot,
                queue=False
            )
            
            # Wire up example buttons
            for btn in example_btns:
                btn.click(
                    lambda x: x,
                    [btn],
                    [msg],
                    queue=False
                ).then(
                    self._wrap_response(),
                    [chatbot, msg, wiki_checkbox],
                    [chatbot, msg]
                )
        
        self.interface = demo
    
    def _wrap_response(self):
        """Helper to create response function with checkbox state"""
        def response(history, message, use_wiki):
            # Add user message
            history.append((message, None))
            
            # Get bot response
            #is_wiki_checked = use_wiki.value
            bot_response = self.respond(message, history, use_wiki)
            
            # Update history
            history[-1] = (message, bot_response)
            return history, ""
        return response
    
    def launch(self):
        self.interface.launch(
            server_name="0.0.0.0",
            allowed_paths=["./"],
            server_port=7861,
            share=True
        )

if __name__ == "__main__":
    chatbot = ChatbotUI()
    chatbot.launch()