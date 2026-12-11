import datetime
import hmac
import hashlib
import os
from functools import wraps
from flask import render_template, request, jsonify, send_file, json
from flask_login import login_user, logout_user, current_user
import jwt
import pandas
from werkzeug.security import generate_password_hash, check_password_hash

import AI_API
from AI_API import generate_adaptive_exam, update_relevance_map
from models import Course, Users
import threading
import uuid
# after EXAM_SESSIONS = {}
HOMEWORK_SESSIONS = {}   # session_id -> session dict
HOMEWORK_LOCKS = {}      # session_id -> threading.Lock


def _homework_solve_worker(session_id, question_ids):
    session = HOMEWORK_SESSIONS.get(session_id)
    if not session:
        return
    session['state'] = 'solving'

    for qid in question_ids:
        q = next((x for x in session['questions'] if x['id'] == qid), None)
        if not q:
            continue
        q['status'] = 'solving'
        try:
            result = AI_API.solve_homework_question(q['text'], session.get('course'))
            q['ai_answer'] = {
                'text': result.get('answer', ''),
                'confidence': result.get('confidence', 'medium'),
                'notes': result.get('notes'),
                'sources': result.get('sources', []),
            }
            q['status'] = 'done'
            q['error'] = None
        except Exception as e:
            q['status'] = 'failed'
            q['error'] = str(e)

    # If nothing left pending or solving, session is done
    if not any(q['status'] in ('pending', 'solving') for q in session['questions']):
        session['state'] = 'done'
    else:
        session['state'] = 'partial'

EXAM_SESSIONS = {}

SECRET_KEY = "your_super_secret_key"
IMAGE_STORAGE_DIR = "IMAGE_STORAGE_DIR"
UPLOAD_DIR = 'user_data_cache'
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)

# =============================================================================
# PADDLE CONFIGURATION
# =============================================================================
# Set these as environment variables on your server. Defaults here are
# placeholders only — replace them via env vars before going live.
#
#   PADDLE_WEBHOOK_SECRET   - copied from Paddle Dashboard → Notifications
#   PADDLE_CREDITS_PRICE_ID - the Price ID (pri_…) for the credits pack
#   PADDLE_PRO_PRICE_ID     - the Price ID (pri_…) for the Pro upgrade
#   PADDLE_CREDITS_PER_PACK - how many credits a single pack purchase grants
#
# IMPORTANT: In Paddle Dashboard → Notifications, create a destination
# pointing at:    https://<your-backend>/api/webhooks/paddle
# and enable the `transaction.completed` event. Copy the webhook secret
# key into PADDLE_WEBHOOK_SECRET.
# =============================================================================
PADDLE_WEBHOOK_SECRET = os.environ.get(
    'PADDLE_WEBHOOK_SECRET', 'pdl_ntfset_REPLACE_ME'
)
PADDLE_CREDITS_PRICE_ID = os.environ.get(
    'PADDLE_CREDITS_PRICE_ID', 'pri_REPLACE_CREDITS'
)
PADDLE_PRO_PRICE_ID = os.environ.get(
    'PADDLE_PRO_PRICE_ID', 'pri_REPLACE_PRO'
)
PADDLE_CREDITS_PER_PACK = int(os.environ.get('PADDLE_CREDITS_PER_PACK', 50))


def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({"message": "Token is missing"}), 401
        try:
            data = jwt.decode(token.replace("Bearer ", ""), SECRET_KEY, algorithms=["HS256"])
            current_user_id = data['user_id']
        except Exception:
            return jsonify({"message": "Token is invalid"}), 401
        return f(current_user_id, *args, **kwargs)
    return decorated


def _verify_paddle_signature(raw_body_bytes, signature_header, secret):
    """Verify a Paddle webhook signature.

    The `Paddle-Signature` header looks like:
        ts=1705501410;h1=abcdef123...
    and the signed payload is `{ts}:{raw_body}`. We HMAC-SHA256 that with
    the webhook secret and compare it to `h1`. The raw bytes of the body
    must be used (not a re-serialised version) or the comparison will fail.

    Returns True only if the signature is valid.
    """
    if not signature_header or not secret:
        return False

    try:
        parts = dict(
            piece.split('=', 1) for piece in signature_header.split(';')
        )
        ts = parts.get('ts')
        h1 = parts.get('h1')
        if not ts or not h1:
            return False

        signed_payload = f"{ts}:".encode('utf-8') + raw_body_bytes
        expected = hmac.new(
            secret.encode('utf-8'),
            signed_payload,
            hashlib.sha256,
        ).hexdigest()

        return hmac.compare_digest(expected, h1)
    except Exception:
        return False


def register_routes(app, db):

        # =========================================================================
    # HOMEWORK MODE
    # =========================================================================
    @app.route('/homework/extract', methods=['POST'])
    @token_required
    def homework_extract(user_id):
        if 'files' not in request.files:
            return jsonify({"status": "error", "message": "No files provided"}), 400

        course = (request.form.get('course') or '').strip()
        files = request.files.getlist('files')
        if not files:
            return jsonify({"status": "error", "message": "No files provided"}), 400

        all_data = []
        tmp_prefix = f"hw_{user_id}_{uuid.uuid4().hex[:8]}"

        try:
            for file in files:
                if not file.filename:
                    continue
                if file.filename.lower().endswith('.pdf'):
                    all_data.extend(AI_API.process_pdf_and_save_images(file, tmp_prefix))
                elif file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    img_path = os.path.join(IMAGE_STORAGE_DIR, f"{tmp_prefix}_{file.filename}")
                    file.save(img_path)
                    all_data.append({'type': 'image', 'content': img_path})

            if not all_data:
                return jsonify({"status": "error", "message": "No readable content found"}), 400

            extracted = AI_API.extract_homework_questions(all_data)
            raw_questions = extracted.get('questions', [])
            if not raw_questions:
                return jsonify({"status": "error", "message": "No questions found in the upload"}), 400

            session_id = str(uuid.uuid4())
            questions = []
            for i, q in enumerate(raw_questions):
                questions.append({
                    'id': f"q{i+1}",
                    'text': (q.get('text') or '').strip(),
                    'type': q.get('type', 'short'),
                    'options': q.get('options'),
                    'hint': q.get('hint'),
                    'ai_answer': None,
                    'evaluation': None,
                    'user_answer': None,
                    'status': 'pending',
                    'error': None,
                })

            HOMEWORK_SESSIONS[session_id] = {
                'id': session_id,
                'user_id': user_id,
                'course': course,
                'questions': questions,
                'state': 'extracted',
                'created_at': datetime.datetime.utcnow().isoformat(),
            }

            return jsonify({
                'status': 'success',
                'session_id': session_id,
                'course': course,
                'questions': questions,
            }), 200

        except Exception as e:
            return jsonify({"status": "error", "message": f"Extraction failed: {str(e)}"}), 500
        finally:
            # Cleanup temp images — questions are text only from this point
            if os.path.exists(IMAGE_STORAGE_DIR):
                for f in os.listdir(IMAGE_STORAGE_DIR):
                    if f.startswith(tmp_prefix):
                        try:
                            os.remove(os.path.join(IMAGE_STORAGE_DIR, f))
                        except Exception:
                            pass

    @app.route('/homework/solve', methods=['POST'])
    @token_required
    def homework_solve(user_id):
        data = request.get_json(force=True)
        session_id = data.get('session_id')
        question_ids = data.get('question_ids') or []

        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404

        if session.get('state') == 'solving':
            return jsonify({"status": "error", "message": "Already solving"}), 409

        if not question_ids:
            question_ids = [q['id'] for q in session['questions'] if q['status'] == 'pending']

        if not question_ids:
            session['state'] = 'done'
            return jsonify({"status": "noop"}), 200

        threading.Thread(
            target=_homework_solve_worker,
            args=(session_id, question_ids),
            daemon=True,
        ).start()
        return jsonify({"status": "started", "session_id": session_id}), 202

    @app.route('/homework/session/<session_id>/status', methods=['GET'])
    @token_required
    def homework_status(user_id, session_id):
        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404

        qs = session['questions']
        return jsonify({
            'state': session['state'],
            'done': sum(1 for q in qs if q['status'] == 'done'),
            'failed': sum(1 for q in qs if q['status'] == 'failed'),
            'solving': sum(1 for q in qs if q['status'] == 'solving'),
            'pending': sum(1 for q in qs if q['status'] == 'pending'),
            'total': len(qs),
        }), 200

    @app.route('/homework/session/<session_id>', methods=['GET'])
    @token_required
    def homework_get_session(user_id, session_id):
        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404
        return jsonify(session), 200

    @app.route('/homework/evaluate', methods=['POST'])
    @token_required
    def homework_evaluate(user_id):
        data = request.get_json(force=True)
        session_id = data.get('session_id')
        question_id = data.get('question_id')
        user_answer = (data.get('user_answer') or '').strip()
        if not user_answer:
            return jsonify({"status": "error", "message": "Empty answer"}), 400

        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404

        q = next((x for x in session['questions'] if x['id'] == question_id), None)
        if not q:
            return jsonify({"status": "error", "message": "Question not found"}), 404

        try:
            reference = (q.get('ai_answer') or {}).get('text', '')
            evaluation = AI_API.evaluate_homework_answer(q['text'], reference, user_answer)
            q['user_answer'] = user_answer
            q['evaluation'] = evaluation
            return jsonify({'status': 'success', 'evaluation': evaluation}), 200
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    @app.route('/homework/session/<session_id>/pdf', methods=['GET'])
    @token_required
    def homework_pdf(user_id, session_id):
        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404
        try:
            pdf_bytes = AI_API.generate_homework_pdf_bytes(session)
            from io import BytesIO
            return send_file(
                BytesIO(pdf_bytes),
                mimetype='application/pdf',
                as_attachment=False,   # let the client render inline
                download_name=f"homework_{session_id[:8]}.pdf",
            )
        except Exception as e:
            return jsonify({"status": "error", "message": f"PDF failed: {str(e)}"}), 500

    @app.route('/homework/session/<session_id>', methods=['DELETE'])
    @token_required
    def homework_delete(user_id, session_id):
        session = HOMEWORK_SESSIONS.get(session_id)
        if not session or session['user_id'] != user_id:
            return jsonify({"status": "error", "message": "Session not found"}), 404
        del HOMEWORK_SESSIONS[session_id]
        HOMEWORK_LOCKS.pop(session_id, None)
        return jsonify({"status": 'success'}), 200
    
    @app.route('/people', methods=['GET', 'POST'])
    def index():
        return 'peeps'

    @app.route('/upload', methods=['POST'])
    @token_required
    def upload_file(user_id):
        if 'files' not in request.files:
            return jsonify({"success": False, "message": "No file field found"}), 400

        course = request.form.get('course')
        is_mathematical = request.form.get('is_mathematical')
        files = request.files.getlist('files')
        print(is_mathematical)
        if is_mathematical == 'true':
            is_mathematical = True
        else:
            is_mathematical = False

        if not course:
            return jsonify({"success": False, "message": "Course name is required"}), 400

        all_data = []

        for file in files:
            if file.filename == '':
                continue

            if file.filename.lower().endswith('.pdf'):
                all_data.extend(AI_API.process_pdf_and_save_images(file, course))
            elif file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(AI_API.IMAGE_STORAGE_DIR, f"{course}_{file.filename}")
                file.save(img_path)
                all_data.append({'type': 'image', 'content': img_path})
                extracted_text = AI_API.extract_text_from_image(img_path)
                if extracted_text:
                    chunks = AI_API.split_text(extracted_text)
                    for chunk in chunks:
                        all_data.append({'type': 'text', 'content': f"[Extracted from image '{file.filename}']: {chunk}"})

        if not all_data:
            return jsonify({"success": False, "message": "No valid files processed"}), 400

        victoria = AI_API.get_vectors(all_data)
        file_path = os.path.join(UPLOAD_DIR, f"{course}.pkl")
        victoria.to_pickle(file_path)

        existing_course = Course.query.filter_by(name=course, user_id=user_id).first()
        if not existing_course:
            new_course = Course(name=course, user_id=user_id, is_mathematical=is_mathematical)
            db.session.add(new_course)
            db.session.commit()

        return jsonify({"success": True, "message": f"Processed {course}"}), 200

    @app.route('/')
    def user(user_id):
       return "here"

    @app.route('/login', methods=['POST'])
    def login():
        data = request.get_json(force=True)
        user = Users.query.filter(Users.username == data.get('username')).first()

        if not user:
            return jsonify({"status": "error", "message": "User not found"}), 404
        if user and check_password_hash(user.password, data.get('password')):
            token = jwt.encode({
                'user_id': user.id,
                'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
            }, SECRET_KEY, algorithm="HS256")
            return jsonify({
                "status": "success",
                "token": token,
                "courses": [c.name for c in user.courses]
            })
        return jsonify({"status": "error", "message": "Invalid credentials"}), 401

    @app.route('/logout/<uid>')
    @token_required
    def logout(uid):
        logout_user()
        return jsonify({"status": "success", "message": "Logged out successfully"}), 200

    @app.route('/signup', methods=['POST', 'GET'])
    def signup():
        if request.method == 'GET':
            return render_template('signup.html')
        if request.method == 'POST':
            data = request.get_json(force=True)
            if data and data.get('username') and data.get('password'):
                name = data.get('name')
                past = data.get('password')
                email = data.get('email')
                level_of_study = data.get('level_of_study')
                current_class = data.get('current_class')
                password = generate_password_hash(past)
                user = Users(username=data.get('username'), password=password, email=email, full_name=name, level_of_study=level_of_study, current_class=current_class)
                db.session.add(user)
                db.session.commit()
                login_user(user)
                token = jwt.encode({
                'user_id': user.id,
                'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
            }, SECRET_KEY, algorithm="HS256")
                return jsonify({
                                "status": "success",
                                "token": token,
                                "courses": [c.name for c in user.courses]
                            })
            return jsonify({
                                "status": "failed",
                                "message": "enter your username",

                            })

    @app.route('/get_question', methods=['POST'])
    @token_required
    def get_question(user_id):
        data = request.get_json(force=True)
        question = data.get('question')
        file_path = os.path.join(UPLOAD_DIR, "f.pkl")
        victoria = pandas.read_pickle(file_path)
        vicky = AI_API.find_best_passage(question, victoria)
        cleaned_text = " ".join(vicky.split())
        return jsonify({"answer": cleaned_text})

    @app.route('/get_topic', methods=['POST'])
    @token_required
    def getttopic(user_id):
        data = request.get_json(force=True)
        course = data.get('course')

        csv_path = os.path.join(UPLOAD_DIR, f"{course}topics.csv")
        pkl_path = os.path.join(UPLOAD_DIR, f"{course}.pkl")

        if not os.path.exists(csv_path):
            victoria = pandas.read_pickle(pkl_path)
            som = AI_API.gettopic(victoria, course)
            x = pandas.DataFrame(som)
            x.to_csv(csv_path, index=False)
        else:
            som = pandas.read_csv(csv_path)
            return jsonify(som['topic'].tolist())

        if isinstance(som['topic'], list):
            return jsonify(som['topic'])
        else:
            return jsonify(som['topic'].tolist())

    @app.route('/ask_ai', methods=['POST'])
    @token_required
    def ask_ai(user_id):
        data = request.get_json(force=True)
        question = data.get('question')
        course = data.get('course')
        history = data.get('history')

        file_path = os.path.join(UPLOAD_DIR, f"{course}.pkl")
        vick = pandas.read_pickle(file_path)
        a = AI_API.find_best_passage(question, vick)
        answer = AI_API.ask(question=question, chunks=a, history=history)
        return jsonify({"answer": answer}), 200

    @app.route('/generate_exam', methods=['POST'])
    @token_required
    def generate_exam(user_id):
        data = request.get_json(force=True)
        course_name = data.get('course')

        if not course_name:
            return jsonify({"status": "error", "message": "Course name is required"}), 400

        try:
            questions_data = generate_adaptive_exam(course_name, upload_dir=UPLOAD_DIR)
            EXAM_SESSIONS[user_id] = questions_data

            return jsonify({
                "status": "success",
                "questions": questions_data
            })

        except FileNotFoundError as e:
            return jsonify({"status": "error", "message": str(e)}), 404
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 500
        except Exception as e:
            return jsonify({"status": "error", "message": f"An unexpected error occurred: {str(e)}"}), 500


    @app.route('/submit_exam', methods=['POST'])
    @token_required
    def submit_exam(user_id):
        data = request.get_json(force=True)
        user_answers = data.get('answers')

        original_exam = EXAM_SESSIONS.get(user_id)
        if not original_exam:
            return jsonify({"message": "No active exam session found"}), 400

        graded_batch = AI_API.grade_exam_batch(original_exam, user_answers)
        results_map = {item['index']: item for item in graded_batch}

        graded_items = []
        total_score = 0

        for i, question_data in enumerate(original_exam):
            ans = user_answers.get(str(i), "")
            result = results_map.get(i, {"score": 0, "feedback": "Grading missed for this item."})

            score = result.get('score', 0)
            feedback = result.get('feedback', 'No feedback provided.')

            graded_items.append({
                "question": question_data['question'],
                "userAnswer": ans,
                "correctAnswer": question_data.get('rubric', 'No specific rubric provided.'),
                "score": score,
                "feedback": feedback
            })
            total_score += score

        EXAM_SESSIONS.pop(user_id, None)

        return jsonify({
            "score": total_score,
            "total": len(original_exam) * 10,
            "items": graded_items
        })


    @app.route('/clarify_item', methods=['POST'])
    @token_required
    def clarify_item(user_id):
        data = request.get_json(force=True)

        question = data.get('question', '')
        user_answer = data.get('userAnswer', '')
        correct_answer = data.get('correctAnswer', '')
        feedback = data.get('feedback', '')
        user_query = data.get('query', '')

        if not user_query:
            return jsonify({"status": "error", "message": "Query cannot be empty"}), 400

        explanation = AI_API.clarify_exam_item(
            question=question,
            user_answer=user_answer,
            correct_answer=correct_answer,
            feedback=feedback,
            user_query=user_query
        )

        return jsonify({"status": "success", "answer": explanation}), 200


    @app.route('/get_relevance', methods=['GET'])
    @token_required
    def get_relevance(user_id):
        course_name = request.args.get('course')
        if not course_name:
            return jsonify({"error": "Course name is required."}), 400

        relevance_file = os.path.join(UPLOAD_DIR, f"{course_name}_relevance.json")

        if not os.path.exists(relevance_file):
            return jsonify({}), 200

        try:
            with open(relevance_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Extract topic_relevance if nested, otherwise return data directly
            if isinstance(data, dict) and "topic_relevance" in data:
                return jsonify(data["topic_relevance"]), 200

            return jsonify(data), 200
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route('/upload_past_questions', methods=['POST'])
    @token_required
    def upload_past_questions(user_id):
        course_name = request.form.get('course')

        if 'file' not in request.files:
            return jsonify({"status": "error", "message": "No file part"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"status": "error", "message": "No selected file"}), 400

        if file and course_name:
            try:
                data_list = AI_API.process_pdf_and_save_images(file, course_name)
                past_questions_text = ""

                for item in data_list:
                    if item['type'] == 'text':
                        past_questions_text += item['content'] + "\n"
                    elif item['type'] == 'image':
                        ocr_text = AI_API.extract_text_from_image(item['content'])
                        if ocr_text:
                            past_questions_text += f"\n[Extracted from image/diagram]: {ocr_text}\n"

                if not past_questions_text.strip():
                    return jsonify({"status": "error", "message": "No readable text or images found in the document."}), 400

                relevance_map = AI_API.update_relevance_map(
                    course_name=course_name,
                    past_questions_text=past_questions_text,
                    upload_dir=UPLOAD_DIR
                )

                # Extract topic_relevance if nested
                if isinstance(relevance_map, dict) and "topic_relevance" in relevance_map:
                    return jsonify(relevance_map["topic_relevance"]), 200

                return jsonify(relevance_map), 200

            except FileNotFoundError as e:
                return jsonify({"status": "error", "message": str(e)}), 404
            except Exception as e:
                return jsonify({"status": "error", "message": f"Processing failed: {str(e)}"}), 500

    @app.route('/study', methods=['POST'])
    @token_required
    def study(user_id):
        data = request.get_json(force=True)
        course = data.get('course')
        topic_value = data.get('topic')
        Courses = Course.query.filter(Course.name == course, Course.user_id == user_id).first()
        is_mathematical = Courses.is_mathematical if course else False
        print(is_mathematical)

        file_path = os.path.join(UPLOAD_DIR, f"{course}topics.csv")
        victoria = pandas.read_csv(file_path)
        result = victoria[victoria['topic'] == topic_value]

        file = os.path.join(UPLOAD_DIR, f"{course}topic.csv")
        vick = pandas.read_csv(file)
        merged = vick.merge(result, on='module_id')
        chunks = merged['content'].tolist()

        if is_mathematical:
            v = AI_API.study(topic_value, chunks)
        else:
            v = AI_API.study2(topic_value, chunks)
        print("v is", v)
        print("is_mathematical is", is_mathematical)
        try:
            return jsonify(v)
        except Exception:
            return jsonify({"raw_output": v})

    @app.route('/delete_course', methods=['POST', 'DELETE'])
    @token_required
    def delete_course(user_id):
        data = request.get_json(force=True)
        course_name = data.get('course')

        if not course_name:
            return jsonify({"status": "error", "message": "Course name is required"}), 400

        # 1. Delete course from the database
        course = Course.query.filter_by(name=course_name, user_id=user_id).first()
        if course:
            db.session.delete(course)
            db.session.commit()

        # 2. Delete generated files in UPLOAD_DIR (.pkl, .csv, and _relevance.json)
        files_to_delete = [
            f"{course_name}.pkl",
            f"{course_name}topics.csv",
            f"{course_name}topic.csv",
            f"{course_name}_relevance.json"
        ]
        for filename in files_to_delete:
            file_path = os.path.join(UPLOAD_DIR, filename)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"Error removing {file_path}: {e}")

        # 3. Delete course images in IMAGE_STORAGE_DIR
        if os.path.exists(IMAGE_STORAGE_DIR):
            for img_file in os.listdir(IMAGE_STORAGE_DIR):
                if img_file.startswith(f"{course_name}_"):
                    img_path = os.path.join(IMAGE_STORAGE_DIR, img_file)
                    try:
                        os.remove(img_path)
                    except Exception as e:
                        print(f"Error removing image {img_path}: {e}")

        # 4. Clear active exam session if one exists for this user
        EXAM_SESSIONS.pop(user_id, None)

        return jsonify({
            "status": "success",
            "message": f"Course '{course_name}' and all associated files deleted successfully."
        }), 200

    @app.route('/add_material', methods=['POST'])
    @token_required
    def add_material(user_id):
        if 'files' not in request.files:
            return jsonify({"success": False, "message": "No file field found"}), 400

        course = request.form.get('course')
        files = request.files.getlist('files')

        if not course:
            return jsonify({"success": False, "message": "Course name is required"}), 400

        # Verify the course actually exists for this user
        existing_course = Course.query.filter_by(name=course, user_id=user_id).first()
        if not existing_course:
            return jsonify({"success": False, "message": "Course not found. Use /upload to create a new course."}), 404

        all_data = []

        # 1. Process new files
        for file in files:
            if file.filename == '':
                continue

            if file.filename.lower().endswith('.pdf'):
                all_data.extend(AI_API.process_pdf_and_save_images(file, course))
            elif file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(AI_API.IMAGE_STORAGE_DIR, f"{course}_{file.filename}")
                file.save(img_path)
                all_data.append({'type': 'image', 'content': img_path})
                extracted_text = AI_API.extract_text_from_image(img_path)
                if extracted_text:
                    chunks = AI_API.split_text(extracted_text)
                    for chunk in chunks:
                        all_data.append({'type': 'text', 'content': f"[Extracted from image '{file.filename}']: {chunk}"})

        if not all_data:
            return jsonify({"success": False, "message": "No valid files processed"}), 400

        # 2. Get vectors for the NEW material
        new_victoria = AI_API.get_vectors(all_data)
        file_path = os.path.join(UPLOAD_DIR, f"{course}.pkl")

        # 3. Merge with EXISTING vectors if the .pkl file exists
        if os.path.exists(file_path):
            try:
                existing_victoria = pandas.read_pickle(file_path)
                # Combine old dataframe and new dataframe
                combined_victoria = pandas.concat([existing_victoria, new_victoria], ignore_index=True)
                combined_victoria.to_pickle(file_path)
            except Exception as e:
                return jsonify({"success": False, "message": f"Failed to merge data: {str(e)}"}), 500
        else:
            # Fallback just in case the file was missing
            new_victoria.to_pickle(file_path)

        # 4. CRITICAL: Delete cached topic CSVs so the AI regenerates topics with the new material included
        topics_csv = os.path.join(UPLOAD_DIR, f"{course}topics.csv")
        topic_csv = os.path.join(UPLOAD_DIR, f"{course}topic.csv")

        for csv_path in [topics_csv, topic_csv]:
            if os.path.exists(csv_path):
                try:
                    os.remove(csv_path)
                except Exception as e:
                    print(f"Note: Could not remove old cache {csv_path}: {e}")

        return jsonify({
            "success": True,
            "message": f"Successfully added new material to '{course}'. Topics will be updated on next load."
        }), 200


    @app.route('/define_document_text', methods=['POST'])
    @token_required
    def define_document_text(user_id):
        data = request.get_json(force=True)
        highlighted_text = data.get('text')

        if not highlighted_text:
            return jsonify({
                "status": "error",
                "explanation": "No text was selected."
            }), 400

        try:
            # Calls the dedicated AI function for defining text
            answer = AI_API.get_semantic_definition(highlighted_text)

            return jsonify({
                "status": "success",
                "explanation": answer
            }), 200

        except Exception as e:
            return jsonify({
                "status": "error",
                "explanation": f"Failed to get definition: {str(e)}"
            }), 500


    @app.route('/ask_document_question', methods=['POST'])
    @token_required
    def ask_document_question(user_id):
        data = request.get_json(force=True)

        highlighted_text = data.get('text')
        pdf_name = data.get('pdf_name', 'Unknown Document')
        question = data.get('question')
        history = data.get('history', [])

        # Ensure both the context text and the user's question are provided
        if not highlighted_text or not question:
            return jsonify({
                "status": "error",
                "answer": "Both selected text and a question are required."
            }), 400

        try:
            # Calls the dedicated AI function for answering specific questions
            answer = AI_API.answer_document_question(
                highlighted_text=highlighted_text,
                question=question,
                pdf_name=pdf_name,
                history=history
            )

            # The frontend expects 'answer' for the chat UI
            return jsonify({
                "status": "success",
                "answer": answer
            }), 200

        except Exception as e:
            return jsonify({
                "status": "error",
                "answer": f"Failed to process document query: {str(e)}"
            }), 500

    # =========================================================================
    # USER INFO
    # =========================================================================
    # Small endpoint the Flutter Store page calls after a Paddle checkout
    # completes (via UserProvider.refreshFromBackend) so the client can pick
    # up the updated credits / Pro status that the webhook below just wrote.
    #
    # NOTE: This assumes the Users model has `credits` (int) and `is_pro`
    # (bool) fields. If they don't exist yet, add them to models.py:
    #
    #     credits = db.Column(db.Integer, default=0, nullable=False)
    #     is_pro  = db.Column(db.Boolean, default=False, nullable=False)
    #
    # and then run a migration or re-create the table.
    # =========================================================================
    @app.route('/api/user', methods=['GET'])
    @token_required
    def get_user_info(user_id):
        user = Users.query.get(user_id)
        if not user:
            return jsonify({"status": "error", "message": "User not found"}), 404

        return jsonify({
            "status": "success",
            "id": user.id,
            "username": user.username,
            "credits": getattr(user, 'credits', 0) or 0,
            "is_pro": bool(getattr(user, 'is_pro', False)),
        }), 200

    # =========================================================================
    # PADDLE WEBHOOK
    # =========================================================================
    # Paddle sends a POST here whenever a transaction event occurs. We only
    # care about `transaction.completed` — that's the moment payment is
    # confirmed and credits / Pro should be granted.
    #
    # Security:
    #   • Every request is verified against the Paddle-Signature header using
    #     the shared webhook secret (HMAC-SHA256 over "{ts}:{raw_body}").
    #   • Unverified requests are rejected with 401.
    #   • Idempotency is tracked on the user record using a comma-separated
    #     list of already-processed transaction IDs, so replaying a webhook
    #     cannot double-grant credits. (A dedicated `paddle_transactions`
    #     table would be cleaner at scale — this approach works fine for
    #     small user counts.)
    #
    # The user is identified via `custom_data.user_id` on the Paddle
    # transaction. Your Flutter app must therefore pass the user's ID into
    # the checkout URL, e.g.:
    #
    #     Uri.parse(_paddleCheckoutBaseUrl).replace(queryParameters: {
    #       'price_id': priceId,
    #       'custom_data[user_id]': userId.toString(),
    #     });
    #
    # Without that, the webhook has no way to know which account to credit.
    # =========================================================================
    @app.route('/api/webhooks/paddle', methods=['POST'])
    def paddle_webhook():
        # Read raw bytes before any Flask parsing touches the body — the
        # signature is computed over the exact bytes Paddle sent.
        raw_body_bytes = request.get_data()
        signature_header = request.headers.get('Paddle-Signature', '')

        if not _verify_paddle_signature(
            raw_body_bytes, signature_header, PADDLE_WEBHOOK_SECRET
        ):
            return jsonify({"status": "error", "message": "Invalid signature"}), 401

        try:
            event = json.loads(raw_body_bytes.decode('utf-8'))
        except Exception:
            return jsonify({"status": "error", "message": "Invalid JSON"}), 400

        event_type = event.get('event_type')

        # Acknowledge events we don't handle so Paddle doesn't retry.
        if event_type != 'transaction.completed':
            return jsonify({"status": "ok", "ignored": event_type}), 200

        data = event.get('data', {}) or {}
        transaction_id = data.get('id')
        custom_data = data.get('custom_data') or {}
        raw_user_id = custom_data.get('user_id')

        if not transaction_id or not raw_user_id:
            # Without a user id we can't fulfil — acknowledge so Paddle stops
            # retrying, but log loudly so we can investigate manually.
            app.logger.warning(
                "Paddle webhook missing transaction_id or user_id: %s",
                event,
            )
            return jsonify({"status": "ok", "message": "Not fulfilled"}), 200

        try:
            user_id_int = int(raw_user_id)
        except (TypeError, ValueError):
            app.logger.warning(
                "Paddle webhook: invalid user_id %r", raw_user_id
            )
            return jsonify({"status": "ok", "message": "Invalid user id"}), 200

        user = Users.query.get(user_id_int)
        if not user:
            app.logger.warning(
                "Paddle webhook: unknown user_id %s", user_id_int
            )
            return jsonify({"status": "ok", "message": "Unknown user"}), 200

        # --- Idempotency check ---
        processed_field = getattr(user, 'processed_transactions', '') or ''
        processed_set = {t for t in processed_field.split(',') if t}
        if transaction_id in processed_set:
            return jsonify({"status": "ok", "message": "Already processed"}), 200

        # --- Determine what to grant from the price IDs in the transaction ---
        items = data.get('items') or []
        price_ids = set()
        for item in items:
            price = item.get('price') or {}
            pid = price.get('id')
            if pid:
                price_ids.add(pid)

        granted = []
        if PADDLE_CREDITS_PRICE_ID in price_ids:
            current_credits = getattr(user, 'credits', 0) or 0
            user.credits = current_credits + PADDLE_CREDITS_PER_PACK
            granted.append(f"+{PADDLE_CREDITS_PER_PACK} credits")

        if PADDLE_PRO_PRICE_ID in price_ids:
            user.is_pro = True
            granted.append("Pro unlocked")

        if not granted:
            # Transaction was for something we don't recognise. Don't mark
            # as processed so a config change could later re-run this.
            app.logger.warning(
                "Paddle webhook: no matching price IDs in %s (got %s)",
                transaction_id, price_ids,
            )
            return jsonify({"status": "ok", "message": "No matching product"}), 200

        # --- Mark processed and commit ---
        processed_set.add(transaction_id)
        user.processed_transactions = ','.join(processed_set)

        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            app.logger.exception("Paddle webhook commit failed: %s", e)
            # Return 500 so Paddle retries — the transaction wasn't applied.
            return jsonify({"status": "error", "message": "DB error"}), 500

        app.logger.info(
            "Paddle webhook: fulfilled transaction %s for user %s (%s)",
            transaction_id, user_id_int, ", ".join(granted),
        )
        return jsonify({"status": "ok"}), 200
