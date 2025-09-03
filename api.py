import argparse
import os

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import cv2


from bts.model import DynamicUNet
from bts.classifier import BrainTumorClassifier




def get_arguments(file=None, ofp=None):
    """Returns the command line arguments as a dict"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', required=False, type=str,
                        help='Single input file name.')
    parser.add_argument('--ofp', required=False,
                        type=str, help='Single output file path with name.Use this if using "file" flag.')
    args = parser.parse_args([f'--file={file}', f'--ofp={ofp}'])
    args = {'file': args.file, 'ofp': args.ofp}
    return args



class Api:
    def __init__(self):
        self.device = torch.device('cpu')

    def call(self, file, ofp):
        """Method saves the predicted image by taking different parameters."""
        if file == None:
            print('"file" flag cant be none')
            return

        model = self._load_model()
        save_path = None
        # For a single file
        if file != None:
            image = self._get_file(file)
            output = self._get_model_output(image, model)

            name, extension = file.split('.')
            save_path = name+'_predicted'+'.'+extension
            if ofp:
                # save_path = os.path.join(ofp,save_path)
                pass
                
            self._save_image(output, save_path)
            print(f'Output Image Saved At {save_path}')

            

            # Load the MRI image and binary mask image
            mri_img = cv2.imread(file)
            mri_img=cv2.resize(mri_img,(512,512))
            mask_img = cv2.imread(save_path, cv2.IMREAD_GRAYSCALE)
            print(mri_img.shape, mask_img.shape)
            # Convert the mask image to binary
            _, binary_mask = cv2.threshold(mask_img, 0, 255, cv2.THRESH_BINARY)
            cv2.imshow('binary_mask',binary_mask)
            # Create a new image layer and paste the binary mask onto it
            overlay = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            overlay[np.where((overlay==[255,255,255]).all(axis=2))] = [0, 0, 255]  # Highlight the tumor in red

            # Set the blending mode of the new layer to "Multiply"
            result = cv2.addWeighted(mri_img, 0.7, overlay, 0.3, 0)
            print(result)
            # Display and save the final image
            cv2.imwrite('static/output/result.jpg', result)
            
            mask_image = cv2.imread(save_path, cv2.IMREAD_GRAYSCALE)

            # Threshold the image to create a binary image
            ret, binary_image = cv2.threshold(mask_image, 0, 255, cv2.THRESH_BINARY)

            # Apply morphological operations to remove noise and smooth edges
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary_image = cv2.erode(binary_image, kernel, iterations=1)
            binary_image = cv2.dilate(binary_image, kernel, iterations=2)

            # Use connected component analysis to extract the tumor region
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image)

            # Find the label of the largest connected component (excluding the background)
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

            # Extract the tumor region by creating a new binary image with only the largest component
            tumor_binary = np.zeros_like(binary_image)
            tumor_binary[labels == largest_label] = 255

            # Calculate the dimensions of the tumor region
            tumor_contours, _ = cv2.findContours(tumor_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            tumor_contour = tumor_contours[0]
            tumor_area = cv2.contourArea(tumor_contour)
            tumor_bounding_box = cv2.boundingRect(tumor_contour)
            tumor_width, tumor_height = tumor_bounding_box[2], tumor_bounding_box[3]

            # Draw the bounding box around the tumor on the original image
            color_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(color_image, (tumor_bounding_box[0], tumor_bounding_box[1]), 
                        (tumor_bounding_box[0] + tumor_bounding_box[2], tumor_bounding_box[1] + tumor_bounding_box[3]),
                        (0, 0, 255), 2)

            pixel_size = 0.1  # for example, if each pixel represents 0.1 millimeters

            # Scale the tumor dimensions with respect to the human brain in millimeters
            brain_volume = 1200  # estimated volume of the human brain in milliliters
            brain_size = (brain_volume / 1000) ** (1/3)  # estimated size of the brain in millimeters
            tumor_area_mm = tumor_area * pixel_size ** 2
            tumor_width_mm = tumor_width * pixel_size
            tumor_height_mm = tumor_height * pixel_size

            # Add text with the tumor dimensions beside the bounding box
            text_height = 10
            text_width = 10

            width_text = f"{tumor_width_mm:.2f} mm"
            width_text_size, _ = cv2.getTextSize(width_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            width_text_x = int(tumor_bounding_box[0] + (tumor_bounding_box[2])/2)
            width_text_y = tumor_bounding_box[1] - text_width
            cv2.putText(color_image, width_text, (width_text_x, width_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Add height label on the bottom edge of the box
            height_text = f"{tumor_height_mm:.2f} mm"
            height_text_size, _ = cv2.getTextSize(height_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            height_text_x = tumor_bounding_box[0] - 8*text_width
            height_text_y = int(tumor_bounding_box[1] + (tumor_bounding_box[3]/2))
            cv2.putText(color_image, height_text, (height_text_x, height_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            
            # Add area label on the top left corner of the box
            # area_text = f"{tumor_area_mm:.2f} mm^2"
            # area_text_size, _ = cv2.getTextSize(area_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            # area_text_x = tumor_bounding_box[0] + text_width
            # area_text_y = tumor_bounding_box[1] - area_text_size[1] - text_height
            # cv2.putText(color_image, area_text, (area_text_x, area_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            cv2.imwrite('static/output/result_box.jpg', color_image)
            with open('static/output/result_area.txt', 'w') as file:
                file.write(str(tumor_area_mm))


    def _load_model(self):
        """Load the saved model and return it."""
        filter_list = [16, 32, 64, 128, 256]

        model = DynamicUNet(filter_list).to(self.device)
        classifier = BrainTumorClassifier(model, self.device)
        model_path = os.path.join(
            'best_models', 'UNet-[16, 32, 64, 128, 256].pt')
        classifier.restore_model(model_path)
        print(
            f'Saved model at location "{model_path}" loaded on {self.device}')
        return model

    def _get_model_output(self, image, model):
        """Returns the saved model output"""
        image = image.view((-1, 1, 512, 512)).to(self.device)
        output = model(image).detach().cpu()
        output = (output > 0.5)
        output = output.numpy()
        output = np.resize((output * 255), (512, 512))
        return output

    def _save_image(self, image, path):
        """Save the image to storage specified by path"""
        image = Image.fromarray(np.uint8(image), 'L')
        image.save(path)

    def _get_file(self, file_name):
        """Load the image by taking file name as input"""
        default_transformation = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((512, 512))
        ])

        image = default_transformation(Image.open(file_name))
        return TF.to_tensor(image)


if __name__ == "__main__":
    args = get_arguments()
    api = Api()
    api.call(**args)
