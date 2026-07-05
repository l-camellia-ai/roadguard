"""
RoadGuard Flask Web 应用
提供路面检测的 Web 界面
"""
import os
import sys
import uuid
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from config import (
    FLASK_HOST, FLASK_PORT, FLASK_DEBUG,
    MAX_CONTENT_LENGTH, UPLOAD_DIR
)
from src.predict import RoadPredictor, FRICTION_CN, MATERIAL_CN

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 全局预测器（延迟加载）
predictor = None

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_predictor():
    """延迟加载预测器"""
    global predictor
    if predictor is None:
        predictor = RoadPredictor()
    return predictor


@app.route("/")
def index():
    """首页"""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """处理图片上传并返回预测结果"""
    if "image" not in request.files:
        return jsonify({"error": "未选择图片"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "未选择图片"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"不支持的文件格式，请上传: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # 保存上传的图片
    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex[:8]}.{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    try:
        # 预测
        model = get_predictor()
        result = model.predict(filepath)

        return jsonify({
            "success": True,
            "image_url": f"/static/uploads/{filename}",
            "result": result,
        })
    except Exception as e:
        return jsonify({"error": f"预测失败: {str(e)}"}), 500


@app.route("/static/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    print(f"\n{'='*50}")
    print(f"  RoadGuard - 智能路面检测系统")
    print(f"  http://localhost:{FLASK_PORT}")
    print(f"{'='*50}\n")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
