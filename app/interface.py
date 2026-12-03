
import gradio as gr

from model import predict
from preprocessing import preprocess_image


def classify(image):
    if image is None:
        return {}

    # Prepare image for the model
    processed = preprocess_image(image)

    if processed is None:
        return {}

    # Verify model input shape
    print("Processed shape:", processed.shape)

    # Get top 3 predictions
    results = predict(processed)

    # Convert results into Gradio format
    return {
        letter: float(probability)
        for letter, probability in results
    }


with gr.Blocks(title="Letter Recognition") as demo:

    gr.Markdown("# Handwritten Letter Recognition")
    gr.Markdown("Draw a letter or upload an image to classify it.")

    with gr.Tab("Draw a letter"):

        drawing = gr.Sketchpad(
            type="numpy",
            image_mode="L",
            canvas_size=(280, 280)
        )

        draw_button = gr.Button("Predict")
        draw_output = gr.Label(num_top_classes=3)

        draw_button.click(
            fn=classify,
            inputs=drawing,
            outputs=draw_output
        )

    with gr.Tab("Upload an image"):

        upload = gr.Image(
            type="numpy",
            image_mode="RGB"
        )

        upload_button = gr.Button("Predict")
        upload_output = gr.Label(num_top_classes=3)

        upload_button.click(
            fn=classify,
            inputs=upload,
            outputs=upload_output
        )


if __name__ == "__main__":
    demo.launch(share=True)
