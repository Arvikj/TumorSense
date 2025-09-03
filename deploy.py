import os
import requests
from flask import Flask, flash, request, redirect, url_for, render_template, session
from werkzeug.utils import secure_filename
import subprocess
from api import *
# from api import get_arguments

UPLOAD_FOLDER = './static/images'
ALLOWED_EXTENSIONS = ['png', 'jpg', 'jpeg']

app = Flask(__name__, template_folder='templates')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = "hello!"


def get_segmented(fname):
    optional_output_file_path = "static/images/"
    args = get_arguments(file=fname, ofp=optional_output_file_path)
    api = Api()
    api.call(**args)


@app.route('/empty_page')
def empty_page():
    filename = session.get('filename', None)
    os.remove(os.path.join(UPLOAD_FOLDER, filename))
    return redirect(url_for('home'))

@app.route('/result')
def result():
    pred = session.get('pred_label', None)
    f_name = session.get('filename', None)
    if(pred=="Pituitary"):
        information="<p>Macroadenomas can put pressure on the pituitary gland, on nerves, on the brain and on other parts of the body nearby. That can cause symptoms such as:</p><p>Headache.<br>Eye problems due to pressure on the optic nerve, especially loss of side vision, also called peripheral vision, and double vision.<br>Pain in the face, sometimes including sinus pain or ear pain.<br>Drooping eyelid.<br>Seizures.<br>Nausea and vomiting.</p>"
    elif(pred=="Meningioma"):
        information="<p>Signs and symptoms of a meningioma typically begin gradually and may be very subtle at first. Depending on where in the brain or, rarely, spine the tumor is situated, signs and symptoms may include:</p><p>Changes in vision, such as seeing double or blurriness<br>Headaches, especially those that are worse in the morning<br>Hearing loss or ringing in the ears<br>Memory loss<br>Loss of smell<br>Seizures<br>Weakness in your arms or legs<br>Language difficulty</p>"
    elif(pred=="Glioma"):
        information="<p>Glioma symptoms depend on the location of the glioma. Symptoms also may depend on the type of glioma, its size and how quickly it's growing.</p><p>Common signs and symptoms of gliomas include:</p><ul><li>Headache, particularly one that hurts the most in the morning.</li><br><li>Nausea and vomiting.</li><br><li>Confusion or a decline in brain function, such as problems with thinking and understanding information.</li><br><li>Memory loss.</li><br><li>Personality changes or irritability.</li><br><li>Vision problems, such as blurred vision, double vision or loss of peripheral vision.</li><br><li>Speech difficulties.</li><br><li>Seizures, especially in someone who hasn't had seizures before.</li><ul>"
    else:
        information="<div class='healthy-message'><h2>🎉 Congratulations! You're Healthy!</h2><p>We're delighted to inform you that our AI analysis has not detected any signs of brain tumors in your scan. This is wonderful news that you can celebrate!</p><h4>What this means:</h4><ul><li><strong>No immediate concerns:</strong> Your brain scan appears normal and healthy</li><li><strong>Peace of mind:</strong> You can rest assured that no tumor-like structures were identified</li><li><strong>Continue your healthy lifestyle:</strong> Keep doing what you're doing to maintain your brain health</li></ul><h4>Moving forward:</h4><ul><li><strong>Regular check-ups:</strong> Continue with routine medical examinations as recommended by your healthcare provider</li><li><strong>Stay vigilant:</strong> While this scan is clear, always report any new or concerning symptoms to your doctor</li><li><strong>Healthy habits:</strong> Maintain a balanced diet, regular exercise, adequate sleep, and stress management</li><li><strong>Follow-up care:</strong> Your doctor may recommend periodic scans based on your medical history and risk factors</li></ul><p><strong>Remember:</strong> This AI analysis is a screening tool, and while it's great news that nothing concerning was detected, always follow your healthcare provider's advice for comprehensive medical care.</p><p class='celebration-text'>Take a moment to appreciate this positive news and share it with your loved ones! 💚</p></div>"
    
    with open('static/output/result_area.txt', 'r') as file:
                area_str = file.read().strip() # read and strip the whitespace
                area_float = float(area_str) # convert the string to a float
                area = int(area_float) # convert the float to an integer
    
    return render_template('result.html', pred=pred, f_name=f_name,information=information, area=area)

@app.route('/', methods=['POST','GET'])
def home():
    try:
        if request.method == 'POST':
            # Validate file upload
            if 'bt_image' not in request.files:
                flash('No file selected', 'error')
                return redirect(request.url)
                
            f = request.files['bt_image']
            
            if f.filename == '':
                flash('No file selected', 'error')
                return redirect(request.url)
            
            filename = str(f.filename)
            print(f"Processing file: {filename}")
            
            if filename != '':
                ext = filename.split(".")
                
                if len(ext) > 1 and ext[1].lower() in ALLOWED_EXTENSIONS:
                    filename = secure_filename(f.filename)
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    
                    # Save the uploaded file
                    f.save(file_path)
                    print(f"File saved to: {file_path}")

                    # Make prediction request
                    try:
                        with open(file_path, 'rb') as img:
                            print("Sending image for prediction...")
                            predicted = requests.post("http://localhost:5000/predict", 
                                                    files={"file": img}, 
                                                    timeout=30).json()
                            print(f"Prediction result: {predicted}")
                    except requests.exceptions.RequestException as e:
                        print(f"Prediction API error: {e}")
                        flash('Error processing image. Please ensure the AI service is running.', 'error')
                        return redirect(request.url)
                    except Exception as e:
                        print(f"Prediction processing error: {e}")
                        flash('Error processing image. Please try again.', 'error')
                        return redirect(request.url)

                    session['pred_label'] = predicted['class_name']
                    
                    # Only perform segmentation if tumor is detected
                    if predicted['class_name'] != 'None':
                        print(f"Tumor detected: {predicted['class_name']}. Performing segmentation...")
                        try:
                            get_segmented(f'static/images/{filename}')
                            im_list = filename.split('.')
                            im = im_list[0]
                            ex = im_list[1] if len(im_list) > 1 else 'jpg'
                            session['filename'] = f"{im}_predicted.{ex}"
                            print(f"Segmentation complete: {session['filename']}")
                        except Exception as e:
                            print(f"Segmentation error: {e}")
                            # Continue without segmentation if it fails
                            session['filename'] = filename
                    else:
                        # For healthy results, use original image without segmentation
                        session['filename'] = filename
                        print("No tumor detected - using original image without segmentation")
                        
                        # Copy original image to result.jpg for consistent display
                        import shutil
                        try:
                            original_path = f'static/images/{filename}'
                            result_path = 'static/output/result.jpg'
                            shutil.copy2(original_path, result_path)
                            print(f"Original image copied to {result_path} for healthy result display")
                        except Exception as e:
                            print(f"Error copying original image: {e}")

                    return redirect(url_for('result'))
                else:
                    flash('Invalid file type. Please upload PNG, JPG, or JPEG files only.', 'error')
                    return redirect(request.url)
            else:
                flash('No file selected', 'error')
                return redirect(request.url)
                
    except Exception as e:
        print(f"Unexpected error in home route: {e}")
        import traceback
        traceback.print_exc()
        flash('An unexpected error occurred. Please try again.', 'error')
        return redirect(request.url)

    return render_template('home.html')


if __name__=="__main__":
    app.run(port=3000)