import sys
import os
from pathlib import Path

# ── إضافة مجلد src للـ path عشان نقدر نعمل import للملفات الموجودة
sys.path.append(str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import json
import glob
import re
from collections import Counter
from PIL import Image
from src.Single_data_preprocessing import preprocess_data

# ── إعداد الصفحة
st.set_page_config(
    page_title="Chest X-Ray Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════
#  HELPERS — كاشات البيانات المشتركة
# ══════════════════════════════════════════════

@st.cache_data(show_spinner="جاري تحميل البيانات...")
def load_data():
    """تحميل df_all, class_idx, idx_class مرة واحدة بس."""
    from src.Single_data_preprocessing import preprocess_data
    return preprocess_data()

@st.cache_data(show_spinner="جاري تقسيم البيانات...")
def load_splits():
    from src.Singel_divide_data import divide_data, get_class_distribution
    x_train, y_train, x_val, y_val, x_test, y_test = divide_data()
    train_counts, val_counts, test_counts = get_class_distribution(y_train, y_val, y_test)
    return x_train, y_train, x_val, y_val, x_test, y_test, train_counts, val_counts, test_counts

def find_tb_logs():
    """يجيب كل مجلدات TensorBoard الموجودة."""
    pattern = "Model_tracking_*"
    dirs = sorted(glob.glob(pattern), reverse=True)
    return dirs

def parse_checkpoint_name(filename):
    """يستخرج الـ metrics من اسم ملف الـ checkpoint."""
    name = Path(filename).stem
    result = {}
    for key in ["epoch", "testL", "testA", "trainL", "trainA"]:
        m = re.search(rf"{key}([\d.]+)", name)
        if m:
            result[key] = float(m.group(1))
    return result

def get_saved_models(model_family: str = None):
    """يجيب ملفات الـ .pth من مسار Single_models فقط.

    يمكن تمرير model_family لتصفية ملفات ResNet أو EfficientNet.
    """
    saved = sorted(glob.glob("Model/Single_models/**/*.pth", recursive=True) + glob.glob("*.pth"))
    if model_family:
        family_key = model_family.lower()
        if "resnet" in family_key:
            saved = [p for p in saved if "resnet" in Path(p).stem.lower()]
        elif "efficientnet" in family_key:
            saved = [p for p in saved if "efficientnet" in Path(p).stem.lower()]
    return saved


def parse_checkpoint_metrics(filename):
    name = Path(filename).stem.lower()
    result = {
        "epoch": None,
        "accuracy": None,
    }
    epoch_match = re.search(r"epoch_?(\d+)", name)
    if epoch_match:
        result["epoch"] = int(epoch_match.group(1))

    for key in ["testa", "vala"]:
        metric_match = re.search(rf"{key}([\d.]+)", name)
        if metric_match:
            result["accuracy"] = float(metric_match.group(1))
            break
    return result


def find_best_model(model_family: str):
    saved = get_saved_models(model_family)
    if not saved:
        return None
    scored = []
    for path in saved:
        metrics = parse_checkpoint_metrics(path)
        acc = metrics.get("accuracy")
        epoch = metrics.get("epoch") or 0
        scored.append((path, acc if acc is not None else -1.0, epoch))
    scored.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return scored[0][0]

# ══════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ══════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🫁 Chest X-Ray Classifier")
    st.markdown("---")
    page = st.radio(
        "الصفحات",
        options=[
            "1 · Project Overview",
            "2 · Exploratory Data Analysis",
            "3 · Model Architecture",
            "4 · Training Results",
            "5 · Live Prediction",
            "6 · Model Evaluation",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("NIH ChestX-ray14 + Pneumonia Dataset")
    st.caption("ResNet-18 · Transfer Learning · CPU")
    st.caption("Single-model branch only — multi-model content is hidden for this branch.")

# ══════════════════════════════════════════════
#  PAGE 1 — PROJECT OVERVIEW
# ══════════════════════════════════════════════

if page == "1 · Project Overview":
    st.title("🫁 Chest X-Ray Disease Classification")
    st.markdown(
        "مشروع Deep Learning لتصنيف صور الأشعة السينية للصدر إلى **14 فئة مرضية** بالإضافة لفئة **Normal**، "
        "باستخدام Transfer Learning على نموذج ResNet-18 المدرّب مسبقاً على ImageNet."
    )

    # ── محاولة تحميل البيانات
    try:
        df_all, class_idx, idx_class = load_data()
        data_loaded = True
    except Exception as e:
        st.warning(f"تعذّر تحميل البيانات من المسار الحالي: `{e}`")
        data_loaded = False

    # ── Metric cards
    col1, col2, col3, col4 = st.columns(4)
    if data_loaded:
        with col1:
            st.metric("إجمالي الصور", f"{len(df_all):,}")
        with col2:
            st.metric("عدد الكلاسات", len(class_idx))
        with col3:
            st.metric("نسبة التدريب", "60%")
        with col4:
            st.metric("حجم الصورة", "224 × 224")
    else:
        with col1: st.metric("إجمالي الصور", "—")
        with col2: st.metric("عدد الكلاسات", "—")
        with col3: st.metric("نسبة التدريب", "60%")
        with col4: st.metric("حجم الصورة", "224 × 224")

    st.markdown("---")

    # ── Datasets
    st.subheader("📂 مصادر البيانات")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**NIH ChestX-ray14**")
        st.markdown(
            "- المصدر: NIH Clinical Center\n"
            "- الملف المستخدم: `BBox_List_2017.csv`\n"
            "- يحتوي على صور مُصنّفة بـ Bounding Box\n"
            "- الفئات: 14 مرضاً مختلفاً"
        )
    with col_b:
        st.markdown("**Chest X-Ray Images (Pneumonia)**")
        st.markdown(
            "- المصدر: Kaggle\n"
            "- المستخدم منه: مجلد `NORMAL` فقط\n"
            "- لتوفير أمثلة لحالات الصدر السليم\n"
            "- Train / Val / Test مقسّمة مسبقاً"
        )

    # ── تقسيم البيانات
    st.subheader("✂️ تقسيم مجموعة البيانات")
    split_data = {
        "المجموعة": ["Train", "Validation", "Test"],
        "النسبة": ["60%", "20%", "20%"],
        "الوصف": [
            "تدريب الموديل وتحديث الأوزان",
            "مراقبة الأداء أثناء التدريب",
            "التقييم النهائي بعد التدريب",
        ],
    }
    st.dataframe(pd.DataFrame(split_data), use_container_width=True, hide_index=True)

    # ── جدول توزيع الكلاسات
    if data_loaded:
        st.subheader("📊 توزيع الكلاسات")
        counts = df_all['Finding Label'].value_counts().reset_index()
        counts.columns = ["الكلاس (index)", "عدد العينات"]
        # ترجمة الـ index للاسم
        counts["اسم الكلاس"] = counts["الكلاس (index)"].map(idx_class)
        counts = counts[["اسم الكلاس", "عدد العينات"]]
        counts["النسبة %"] = (counts["عدد العينات"] / counts["عدد العينات"].sum() * 100).round(2)
        st.dataframe(counts, use_container_width=True, hide_index=True)

    # ── Pipeline
    st.subheader("⚙️ خط الأنابيب (Pipeline)")
    st.code(
        "get_data.py  →  data_preprocessing.py  →  divide_data.py\n"
        "     →  transfer_data.py (CustomImageDataset + DataLoader)\n"
        "     →  Models.py (ResNet18 + custom head)\n"
        "     →  train_step.py (training loop + TensorBoard)",
        language="text",
    )

# ══════════════════════════════════════════════
#  PAGE 2 — EDA
# ══════════════════════════════════════════════

elif page == "2 · Exploratory Data Analysis":
    st.title("📊 Exploratory Data Analysis")

    try:
        df_all, class_idx, idx_class = load_data()
        x_train, y_train, x_val, y_val, x_test, y_test, train_counts, val_counts, test_counts = load_splits()
        data_loaded = True
    except Exception as e:
        st.warning(f"تعذّر تحميل البيانات: `{e}`")
        data_loaded = False

    if data_loaded:
        # ── ترجمة الـ counts للأسماء
        classes = [idx_class[i] for i in sorted(idx_class.keys())]

        train_vals = [train_counts.get(i, 0) for i in sorted(idx_class.keys())]
        val_vals   = [val_counts.get(i, 0)   for i in sorted(idx_class.keys())]
        test_vals  = [test_counts.get(i, 0)  for i in sorted(idx_class.keys())]

        # ── Metric cards
        col1, col2, col3 = st.columns(3)
        col1.metric("Train", f"{sum(train_vals):,} صورة")
        col2.metric("Validation", f"{sum(val_vals):,} صورة")
        col3.metric("Test", f"{sum(test_vals):,} صورة")

        st.markdown("---")

        # ── Bar chart توزيع الكلاسات
        st.subheader("توزيع الكلاسات في Train / Val / Test")
        x = np.arange(len(classes))
        width = 0.28
        fig, ax = plt.subplots(figsize=(14, 5))
        bars1 = ax.bar(x - width, train_vals, width, label="Train",      color="#378ADD")
        bars2 = ax.bar(x,         val_vals,   width, label="Validation",  color="#EF9F27")
        bars3 = ax.bar(x + width, test_vals,  width, label="Test",        color="#1D9E75")
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=9)
        ax.set_ylabel("عدد العينات")
        ax.legend()
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        # ── Pie chart للـ Train
        col_pie, col_table = st.columns([1, 1])
        with col_pie:
            st.subheader("نسب الكلاسات في مجموعة التدريب")
            fig2, ax2 = plt.subplots(figsize=(6, 6))
            colors = cm.tab20.colors
            wedges, texts, autotexts = ax2.pie(
                train_vals, labels=classes, autopct='%1.1f%%',
                startangle=140, colors=colors[:len(classes)],
                textprops={"fontsize": 8}
            )
            ax2.axis("equal")
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        with col_table:
            st.subheader("جدول التوزيع التفصيلي")
            df_dist = pd.DataFrame({
                "الكلاس": classes,
                "Train":  train_vals,
                "Val":    val_vals,
                "Test":   test_vals,
            })
            df_dist["الإجمالي"] = df_dist["Train"] + df_dist["Val"] + df_dist["Test"]
            st.dataframe(df_dist, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── عرض عينات صور
        st.subheader("🖼️ عينة صورة من كل كلاس")
        st.caption("الصور مأخوذة من مجموعة التدريب مباشرة")

        num_classes = len(classes)
        cols_per_row = 5
        rows = (num_classes + cols_per_row - 1) // cols_per_row

        img_idx_map = {}
        for i, cls_idx_num in enumerate(sorted(idx_class.keys())):
            positions = np.where(np.array(y_train) == cls_idx_num)[0]
            if len(positions) > 0:
                img_idx_map[cls_idx_num] = positions[0]

        for row in range(rows):
            cols = st.columns(cols_per_row)
            for col_num in range(cols_per_row):
                cls_num = row * cols_per_row + col_num
                if cls_num >= num_classes:
                    break
                cls_idx_num = sorted(idx_class.keys())[cls_num]
                cls_name = idx_class[cls_idx_num]
                with cols[col_num]:
                    if cls_idx_num in img_idx_map:
                        img_path = x_train[img_idx_map[cls_idx_num]]
                        try:
                            img = Image.open(img_path).convert("L")
                            st.image(img, caption=cls_name, use_container_width=True)
                        except Exception:
                            st.markdown(f"**{cls_name}**\n\n_صورة غير متاحة_")
                    else:
                        st.markdown(f"**{cls_name}**\n\n_لا توجد عينة_")
    else:
        st.info("تأكد أن الـ data paths صحيحة وأن ملفات CSV موجودة.")

# ══════════════════════════════════════════════
#  PAGE 3 — MODEL ARCHITECTURE
# ══════════════════════════════════════════════

elif page == "3 · Model Architecture":
    st.title("🏗️ Model Architecture")

    try:
        _, class_idx, idx_class = load_data()
        num_classes = len(class_idx)
    except Exception:
        num_classes = "—"
        st.warning("تعذّر تحميل البيانات لحساب عدد الكلاسات.")

    # ── Hyperparameters
    st.subheader("⚙️ Hyperparameters")
    hp_data = {
        "المعامل": [
            "Backbone",
            "Pretrained weights",
            "Backbone layers",
            "Classifier head",
            "Dropout rate",
            "Output neurons",
            "Loss function",
            "Optimizer",
            "Learning rate",
            "Weight decay",
            "Epochs",
            "Batch size",
            "Image size",
            "Device",
        ],
        "القيمة": [
            "ResNet-18",
            "ImageNet (ResNet18_Weights.DEFAULT)",
            "Frozen (requires_grad = False)",
            "Dropout → Linear",
            "0.3",
            str(num_classes),
            "CrossEntropyLoss",
            "Adam",
            "1e-3",
            "1e-5",
            "30",
            "32",
            "224 × 224 px",
            "CPU",
        ],
    }
    st.dataframe(pd.DataFrame(hp_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Architecture diagram (text)
    st.subheader("🔍 بنية الموديل")

    col_frozen, col_trainable = st.columns(2)

    with col_frozen:
        st.markdown("#### ❄️ Frozen Layers (لا تُحدَّث)")
        st.code(
            "ResNet-18 Backbone\n"
            "├── conv1       (7×7, 64)\n"
            "├── bn1 + relu + maxpool\n"
            "├── layer1      (64 channels)\n"
            "├── layer2      (128 channels)\n"
            "├── layer3      (256 channels)\n"
            "├── layer4      (512 channels)\n"
            "└── avgpool     → (512,)",
            language="text",
        )

    with col_trainable:
        st.markdown("#### 🔥 Trainable Head (تُحدَّث)")
        st.code(
            f"model.fc = nn.Sequential(\n"
            f"    nn.Dropout(p=0.3),\n"
            f"    nn.Linear(512, {num_classes})\n"
            f")",
            language="python",
        )

    st.markdown("---")

    # ── Data transforms
    st.subheader("🔄 Data Transforms")
    col_train_t, col_test_t = st.columns(2)
    with col_train_t:
        st.markdown("**Train Transform** (مع Augmentation)")
        st.code(
            "Resize(224, 224)\n"
            "TrivialAugmentWide()   ← augmentation\n"
            "ToTensor()\n"
            "Normalize(\n"
            "  mean=[0.485, 0.456, 0.406],\n"
            "  std =[0.229, 0.224, 0.225]\n"
            ")",
            language="text",
        )
    with col_test_t:
        st.markdown("**Test / Val Transform** (بدون Augmentation)")
        st.code(
            "Resize(224, 224)\n"
            "ToTensor()\n"
            "Normalize(\n"
            "  mean=[0.485, 0.456, 0.406],\n"
            "  std =[0.229, 0.224, 0.225]\n"
            ")",
            language="text",
        )

    st.markdown("---")

    # ── Checkpoint naming convention
    st.subheader("💾 نظام حفظ الـ Checkpoints")
    st.markdown(
        "الموديل بيتحفظ تلقائياً لما يحقق `test_loss < 0.8` أو `test_acc > 0.8`:"
    )
    st.code(
        "Model/2/best_{model_name}_epoch_{N}"
        "_testL{loss}_testA{acc}"
        "_trainL{loss}_trainA{acc}.pth",
        language="text",
    )

    # ── الـ checkpoints الموجودة
    saved = get_saved_models()
    if saved:
        st.markdown(f"**الملفات المحفوظة حالياً** ({len(saved)} ملف):")
        ckpt_rows = []
        for f in saved:
            meta = parse_checkpoint_name(f)
            meta["الملف"] = Path(f).name
            ckpt_rows.append(meta)
        df_ckpt = pd.DataFrame(ckpt_rows)
        # رتب الأعمدة
        cols_order = ["الملف", "epoch", "testA", "testL", "trainA", "trainL"]
        cols_order = [c for c in cols_order if c in df_ckpt.columns]
        st.dataframe(df_ckpt[cols_order], use_container_width=True, hide_index=True)
    else:
        st.info("لا توجد ملفات .pth في المجلد الحالي.")

# ══════════════════════════════════════════════
#  PAGE 4 — TRAINING RESULTS
# ══════════════════════════════════════════════

elif page == "4 · Training Results":
    st.title("📈 Training Results")

    saved = get_saved_models()

    if not saved:
        st.warning(
            "لم يتم العثور على ملفات .pth. "
            "لعرض النتائج، تأكد أن ملفات الأوزان موجودة في مجلد `Model/`."
        )

    # ── اختيار ملف TensorBoard
    tb_dirs = find_tb_logs()

    if tb_dirs:
        st.subheader("📂 سجلات TensorBoard المتاحة")
        selected_tb = st.selectbox("اختار الـ run", tb_dirs)

        # قراءة الـ TF events باستخدام tensorboard
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            ea = EventAccumulator(selected_tb)
            ea.Reload()
            tags = ea.Tags().get("scalars", [])

            if tags:
                # استخراج البيانات
                def get_scalar(tag):
                    try:
                        events = ea.Scalars(tag)
                        return [e.step for e in events], [e.value for e in events]
                    except Exception:
                        return [], []

                train_loss_steps, train_loss_vals = get_scalar("Loss/train_loss")
                test_loss_steps,  test_loss_vals  = get_scalar("Loss/test_loss")
                train_acc_steps,  train_acc_vals  = get_scalar("Accuracy/train_acc")
                test_acc_steps,   test_acc_vals   = get_scalar("Accuracy/test_acc")

                # ── Metric cards
                if test_acc_vals:
                    best_acc  = max(test_acc_vals)
                    best_loss = min(test_loss_vals) if test_loss_vals else None
                    best_epoch = test_acc_vals.index(best_acc) + 1

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Best Test Accuracy",  f"{best_acc:.4f}")
                    col2.metric("Best Test Loss",       f"{best_loss:.4f}" if best_loss else "—")
                    col3.metric("Best Epoch",           best_epoch)
                    col4.metric("Total Epochs",         len(test_acc_vals))

                st.markdown("---")

                # ── Loss curve
                st.subheader("Loss عبر الـ Epochs")
                fig_loss, ax_loss = plt.subplots(figsize=(10, 4))
                if train_loss_vals:
                    ax_loss.plot(train_loss_steps, train_loss_vals, label="Train Loss",      color="#378ADD", linewidth=2)
                if test_loss_vals:
                    ax_loss.plot(test_loss_steps,  test_loss_vals,  label="Validation Loss", color="#D85A30", linewidth=2)
                ax_loss.set_xlabel("Epoch")
                ax_loss.set_ylabel("Loss")
                ax_loss.legend()
                ax_loss.spines[['top', 'right']].set_visible(False)
                fig_loss.tight_layout()
                st.pyplot(fig_loss)
                plt.close(fig_loss)

                # ── Accuracy curve
                st.subheader("Accuracy عبر الـ Epochs")
                fig_acc, ax_acc = plt.subplots(figsize=(10, 4))
                if train_acc_vals:
                    ax_acc.plot(train_acc_steps, train_acc_vals, label="Train Accuracy",      color="#1D9E75", linewidth=2)
                if test_acc_vals:
                    ax_acc.plot(test_acc_steps,  test_acc_vals,  label="Validation Accuracy", color="#EF9F27", linewidth=2)
                ax_acc.set_xlabel("Epoch")
                ax_acc.set_ylabel("Accuracy")
                ax_acc.legend()
                ax_acc.spines[['top', 'right']].set_visible(False)
                fig_acc.tight_layout()
                st.pyplot(fig_acc)
                plt.close(fig_acc)

                st.markdown("---")

                # ── جدول epoch-by-epoch
                st.subheader("جدول النتائج epoch-by-epoch")
                max_len = max(len(train_loss_vals), len(test_loss_vals),
                              len(train_acc_vals), len(test_acc_vals), 1)

                def pad(lst, n): return lst + [None] * (n - len(lst))

                df_results = pd.DataFrame({
                    "Epoch":       list(range(1, max_len + 1)),
                    "Train Loss":  [round(v, 4) if v is not None else None for v in pad(train_loss_vals, max_len)],
                    "Train Acc":   [round(v, 4) if v is not None else None for v in pad(train_acc_vals,  max_len)],
                    "Test Loss":   [round(v, 4) if v is not None else None for v in pad(test_loss_vals,  max_len)],
                    "Test Acc":    [round(v, 4) if v is not None else None for v in pad(test_acc_vals,   max_len)],
                })
                st.dataframe(df_results, use_container_width=True, hide_index=True, height=350)

            else:
                st.info("لا توجد scalar tags في هذا الـ run. شغّل التدريب أولاً.")
        except ImportError:
            st.error("مكتبة `tensorboard` غير مثبّتة. شغّل: `pip install tensorboard`")
        except Exception as e:
            st.error(f"خطأ في قراءة TensorBoard logs: {e}")

    else:
        # ── إذا مفيش TensorBoard logs، اقرأ من اسم الـ checkpoint
        if saved:
            st.subheader("نتائج من أسماء ملفات الـ Checkpoints")
            st.caption("لم يتم العثور على TensorBoard logs — النتائج مستخرجة من أسماء الملفات")
            rows = []
            for f in saved:
                meta = parse_checkpoint_name(f)
                meta["الملف"] = Path(f).name
                rows.append(meta)
            df_ckpt = pd.DataFrame(rows)
            st.dataframe(df_ckpt, use_container_width=True, hide_index=True)
        else:
            st.info(
                "لم يتم العثور على نتائج تدريب. "
                "شغّل `python Models.py` أولاً لتوليد الـ logs."
            )

# ══════════════════════════════════════════════
#  PAGE 5 — LIVE PREDICTION
# ══════════════════════════════════════════════

elif page == "5 · Live Prediction":
    st.title("🔬 Live Prediction")
    st.markdown("ارفع صورة X-ray وسيقوم الموديل بتشخيصها فوراً.")

    # ── اختيار عائلة الموديل
    model_family = st.selectbox(
        "اختار نوع الموديل",
        ["ResNet-18", "EfficientNet_B0"],
    )

    saved_models = get_saved_models(model_family)
    if not saved_models:
        st.warning(
            "لم يتم العثور على موديل مناسب. "
            "تأكد أن ملفات الأوزان موجودة في `Model/Single_models/` وأن الاسم يحتوي على ResNet أو EfficientNet."
        )
        st.stop()

    saved_models = sorted(
        saved_models,
        key=lambda p: (
            parse_checkpoint_metrics(p).get("accuracy") or 0,
            parse_checkpoint_metrics(p).get("epoch") or 0,
        ),
        reverse=True,
    )

    selected_model_path = st.selectbox(
        "اختار ملف الأوزان",
        saved_models,
        format_func=lambda p: Path(p).name,
    )

    # ── تحميل الموديل
    @st.cache_resource(show_spinner="جاري تحميل الموديل...")
    def load_model(model_path, num_cls):
        import torch
        from torch import nn
        from torchvision.models import resnet18, ResNet18_Weights, efficientnet_b0, EfficientNet_B0_Weights

        model_name = Path(model_path).stem.lower()
        if "efficientnet" in model_name:
            try:
                model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            except Exception:
                model = efficientnet_b0(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            in_features = model.classifier[1].in_features if isinstance(model.classifier, nn.Sequential) else model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_cls),
            )
        else:
            try:
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception:
                model = resnet18(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(model.fc.in_features, num_cls),
            )

        state = torch.load(model_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        return model

    try:
        _, class_idx, idx_class = load_data()
        num_cls = len(class_idx)
        model_loaded = load_model(selected_model_path, num_cls)
        st.success(f"تم تحميل الموديل: `{Path(selected_model_path).name}`")
    except Exception as e:
        st.error(f"خطأ في تحميل الموديل: {e}")
        st.stop()

    # ── رفع الصورة
    uploaded = st.file_uploader(
        "ارفع صورة X-ray (PNG / JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded:
        import torch
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        img = Image.open(uploaded).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)

        with torch.inference_mode():
            logits = model_loaded(img_tensor)
            probs  = torch.softmax(logits, dim=1).squeeze().numpy()

        top_idx  = int(np.argmax(probs))
        top_cls  = idx_class[top_idx]
        top_conf = probs[top_idx]

        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.image(img, caption="الصورة المرفوعة", use_container_width=True)

        with col_result:
            st.markdown("### نتيجة التشخيص")
            if top_cls == "Normal":
                st.success(f"**{top_cls}** — {top_conf*100:.1f}%")
            else:
                st.error(f"**{top_cls}** — {top_conf*100:.1f}%")

            st.markdown("---")
            st.markdown("### احتمالية كل كلاس")

            all_classes = [idx_class[i] for i in range(len(idx_class))]
            sorted_indices = np.argsort(probs)[::-1]
            sorted_classes = [all_classes[i] for i in sorted_indices]
            sorted_probs   = probs[sorted_indices]

            fig_bar, ax_bar = plt.subplots(figsize=(5, 5))
            colors_bar = ["#1D9E75" if c == "Normal" else "#378ADD" for c in sorted_classes]
            colors_bar[0] = "#D85A30"  # الأعلى دائماً باللون البرتقالي
            ax_bar.barh(sorted_classes[::-1], sorted_probs[::-1] * 100, color=colors_bar[::-1])
            ax_bar.set_xlabel("Confidence %")
            ax_bar.spines[['top', 'right']].set_visible(False)
            fig_bar.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

# ══════════════════════════════════════════════
#  PAGE 6 — MODEL EVALUATION
# ══════════════════════════════════════════════

elif page == "6 · Model Evaluation":
    st.title("📋 Model Evaluation")
    st.markdown(
        "تقييم شامل للموديل على مجموعة الـ **Test** باستخدام "
        "Confusion Matrix و Classification Report."
    )

    model_family = st.selectbox(
        "اختار نوع الموديل للتقييم",
        ["ResNet-18", "EfficientNet_B0"],
    )

    saved_models = get_saved_models(model_family)
    if not saved_models:
        st.warning(
            "لم يتم العثور على موديل مناسب للتقييم. "
            "تأكد أن ملفات الأوزان موجودة في `Model/Single_models/` وأن الاسم يحتوي على ResNet أو EfficientNet."
        )
        st.stop()

    saved_models = sorted(
        saved_models,
        key=lambda p: (
            parse_checkpoint_metrics(p).get("accuracy") or 0,
            parse_checkpoint_metrics(p).get("epoch") or 0,
        ),
        reverse=True,
    )

    selected_model_path = st.selectbox(
        "اختار ملف الأوزان للتقييم",
        saved_models,
        format_func=lambda p: Path(p).name,
    )

    @st.cache_resource(show_spinner="جاري تحميل الموديل...")
    def load_eval_model(model_path, num_cls):
        import torch
        from torch import nn
        from torchvision.models import resnet18, ResNet18_Weights, efficientnet_b0, EfficientNet_B0_Weights

        model_name = Path(model_path).stem.lower()
        if "efficientnet" in model_name:
            try:
                model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            except Exception:
                model = efficientnet_b0(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            in_features = model.classifier[1].in_features if isinstance(model.classifier, nn.Sequential) else model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_cls),
            )
        else:
            try:
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception:
                model = resnet18(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(model.fc.in_features, num_cls),
            )

        state = torch.load(model_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        return model

    try:
        _, class_idx, idx_class = load_data()
        num_cls = len(class_idx)
        eval_model = load_eval_model(selected_model_path, num_cls)
        st.success(f"تم تحميل الموديل: `{Path(selected_model_path).name}`")
    except Exception as e:
        st.error(f"خطأ في تحميل الموديل: {e}")
        st.stop()

    if st.button("▶️ ابدأ التقييم على مجموعة الـ Test", type="primary"):
        import torch
        from sklearn.metrics import (
            confusion_matrix,
            classification_report,
            ConfusionMatrixDisplay,
        )

        try:
            x_train, y_train, x_val, y_val, x_test, y_test, _, _, _ = load_splits()

            from torchvision import transforms
            from torch.utils.data import DataLoader
            from src.Single_transfer_data import CustomImageDataset

            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

            test_dataset = CustomImageDataset(
                image_paths=x_test, labels=y_test, transform=test_transform
            )
            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

            all_preds, all_labels = [], []
            progress = st.progress(0, text="جاري التقييم...")
            total_batches = len(test_loader)

            with torch.inference_mode():
                for i, (X, y) in enumerate(test_loader):
                    if not isinstance(y, torch.Tensor):
                        y = torch.tensor(y, dtype=torch.long)
                    elif y.dtype in [torch.float32, torch.float64]:
                        y = y.long()
                    logits = eval_model(X)
                    preds  = logits.argmax(dim=1)
                    all_preds.extend(preds.numpy().tolist())
                    all_labels.extend(y.numpy().tolist())
                    progress.progress((i + 1) / total_batches, text=f"Batch {i+1}/{total_batches}")

            progress.empty()

            class_names = [idx_class[i] for i in sorted(idx_class.keys())]
            all_preds_arr  = np.array(all_preds)
            all_labels_arr = np.array(all_labels)

            # ── Overall metrics
            overall_acc = (all_preds_arr == all_labels_arr).mean()
            col1, col2, col3 = st.columns(3)
            col1.metric("Overall Accuracy", f"{overall_acc*100:.2f}%")
            col2.metric("Total Test Samples", f"{len(all_labels_arr):,}")
            col3.metric("Correct Predictions", f"{(all_preds_arr == all_labels_arr).sum():,}")

            st.markdown("---")

            # ── Confusion Matrix
            st.subheader("Confusion Matrix")
            cm_arr = confusion_matrix(all_labels_arr, all_preds_arr)
            fig_cm, ax_cm = plt.subplots(figsize=(10, 8))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm_arr,
                display_labels=class_names,
            )
            disp.plot(ax=ax_cm, colorbar=True, cmap="Blues", xticks_rotation=45)
            ax_cm.set_title("Confusion Matrix — Test Set")
            fig_cm.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

            st.markdown("---")

            # ── Classification Report
            st.subheader("Classification Report")
            report_dict = classification_report(
                all_labels_arr, all_preds_arr,
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )
            df_report = pd.DataFrame(report_dict).T.round(4)
            # احذف الصفوف الإجمالية المكررة
            df_report = df_report.drop(
                index=[i for i in df_report.index if "avg" in i or "accuracy" in i],
                errors="ignore"
            )
            df_report = df_report[["precision", "recall", "f1-score", "support"]]
            df_report.index.name = "Class"
            st.dataframe(df_report, use_container_width=True)

            st.markdown("---")

            # ── Per-class accuracy bar chart
            st.subheader("Accuracy لكل كلاس")
            per_class_acc = []
            for i, cls in enumerate(sorted(idx_class.keys())):
                mask = all_labels_arr == i
                if mask.sum() > 0:
                    acc = (all_preds_arr[mask] == i).mean()
                    per_class_acc.append((idx_class[i], acc))

            if per_class_acc:
                per_class_acc.sort(key=lambda x: x[1], reverse=True)
                names_sorted = [x[0] for x in per_class_acc]
                accs_sorted  = [x[1] * 100 for x in per_class_acc]

                fig_cls, ax_cls = plt.subplots(figsize=(10, 5))
                bar_colors = ["#1D9E75" if a >= 80 else "#EF9F27" if a >= 60 else "#D85A30"
                              for a in accs_sorted]
                ax_cls.bar(names_sorted, accs_sorted, color=bar_colors)
                ax_cls.set_ylabel("Accuracy %")
                ax_cls.set_ylim(0, 110)
                ax_cls.axhline(y=80, color="#378ADD", linestyle="--", linewidth=1, label="80% threshold")
                plt.xticks(rotation=40, ha="right", fontsize=9)
                ax_cls.spines[['top', 'right']].set_visible(False)
                ax_cls.legend()
                fig_cls.tight_layout()
                st.pyplot(fig_cls)
                plt.close(fig_cls)

        except Exception as e:
            st.error(f"حدث خطأ أثناء التقييم: {e}")
            st.exception(e)
