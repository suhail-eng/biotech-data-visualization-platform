import os
import uuid

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Use a non-interactive backend so plots can be generated on a server.
matplotlib.use("Agg")

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
GRAPH_FOLDER = os.path.join("static", "graphs")
ALLOWED_EXTENSIONS = {"csv"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["GRAPH_FOLDER"] = GRAPH_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)


def allowed_file(filename: str) -> bool:
    """Check if uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clear_old_graphs() -> None:
    """Remove old graph images to avoid showing previous uploads."""
    for file_name in os.listdir(app.config["GRAPH_FOLDER"]):
        if file_name.endswith(".png"):
            file_path = os.path.join(app.config["GRAPH_FOLDER"], file_name)
            try:
                os.remove(file_path)
            except OSError:
                # If a file cannot be removed, continue without crashing.
                pass


def generate_graphs(df: pd.DataFrame) -> list[str]:
    """
    Generate line, bar, and histogram plots for each numeric column.
    Returns a list of graph image paths relative to the static folder.
    """
    graph_paths: list[str] = []
    numeric_columns = df.select_dtypes(include="number").columns.tolist()

    if not numeric_columns:
        return graph_paths

    sns.set_theme(style="whitegrid")
    unique_prefix = uuid.uuid4().hex[:8]

    for col in numeric_columns:
        # Convert to numeric and drop invalid values safely.
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue

        # Build file-safe names for graph image files.
        safe_col = secure_filename(str(col)) or "column"

        # 1) Line plot for trends
        plt.figure(figsize=(8, 4))
        plt.plot(series.index, series.values, marker="o", linewidth=1.5)
        plt.title(f"Line Plot of {col}")
        plt.xlabel("Index")
        plt.ylabel(col)
        plt.tight_layout()
        line_name = f"{unique_prefix}_{safe_col}_line.png"
        line_path = os.path.join(app.config["GRAPH_FOLDER"], line_name)
        plt.savefig(line_path)
        plt.close()
        graph_paths.append(f"graphs/{line_name}")

        # 2) Bar chart for comparisons
        plt.figure(figsize=(8, 4))
        plt.bar(series.index.astype(str), series.values)
        plt.title(f"Bar Chart of {col}")
        plt.xlabel("Index")
        plt.ylabel(col)
        plt.xticks(rotation=45)
        plt.tight_layout()
        bar_name = f"{unique_prefix}_{safe_col}_bar.png"
        bar_path = os.path.join(app.config["GRAPH_FOLDER"], bar_name)
        plt.savefig(bar_path)
        plt.close()
        graph_paths.append(f"graphs/{bar_name}")

        # 3) Histogram for distribution
        plt.figure(figsize=(8, 4))
        sns.histplot(series, kde=True, bins=20)
        plt.title(f"Histogram of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        hist_name = f"{unique_prefix}_{safe_col}_hist.png"
        hist_path = os.path.join(app.config["GRAPH_FOLDER"], hist_name)
        plt.savefig(hist_path)
        plt.close()
        graph_paths.append(f"graphs/{hist_name}")

    return graph_paths


@app.route("/", methods=["GET", "POST"])
def index():
    message = ""
    graph_paths: list[str] = []

    if request.method == "POST":
        file = request.files.get("dataset")

        if not file or file.filename == "":
            message = "Please select a CSV file to upload."
            return render_template("index.html", message=message, graph_paths=graph_paths)

        if not allowed_file(file.filename):
            message = "Invalid file type. Please upload a .csv file."
            return render_template("index.html", message=message, graph_paths=graph_paths)

        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(upload_path)

        try:
            # Read file and allow pandas to infer most common missing values.
            df = pd.read_csv(upload_path)
            if df.empty:
                message = "The uploaded CSV file is empty."
                return render_template("index.html", message=message, graph_paths=graph_paths)

            clear_old_graphs()
            graph_paths = generate_graphs(df)

            if not graph_paths:
                message = "No valid numeric columns found to generate graphs."
            else:
                message = "Graphs generated successfully."

        except Exception as exc:
            message = f"Could not process the file. Please check CSV format. Error: {exc}"

    return render_template("index.html", message=message, graph_paths=graph_paths)


if __name__ == "__main__":
    app.run(debug=True)
