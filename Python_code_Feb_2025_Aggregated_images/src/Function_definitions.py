import numpy as np
import glob
import matplotlib.pyplot as plt
import gc 

# def process_spectral_images(dataframe, folder_path, side, height=512, width=512, aggregate_pixel_height=15, aggregate_pixel_width=15):
#     """
#     Process hyperspectral images by cropping to fit an exact grid and aggregating pixels.

#     Parameters:
#     - dataframe: Pandas DataFrame containing image metadata
#     - side: Specifies which column to use for spectral folder ('a', 'b', etc.)
#     - height: Default image height
#     - width: Default image width
#     - aggregate_pixel_height: Number of rows in aggregated output
#     - aggregate_pixel_width: Number of columns in aggregated output

#     Returns:
#     - processed_images: List of 15x15 aggregated images
#     - file_metadata: List of associated file metadata (rows from dataframe)
#     """

#     processed_images = []
#     file_metadata = []

#     for index, row in dataframe.iterrows():
#         print(f"Processing {index + 1}/{len(dataframe)}")

#         spectral_link = row[f'Spectral_folder_{side}']
#         # print(spectral_link)
#         # data_file_path = f"{folder_path}/{spectral_link}/results/*.dat"
#         # print(data_file_path)
#         dat_files = glob.glob(f"{folder_path}/{spectral_link}/results/*.dat")
        
#         if not dat_files:
#             print(f"No .dat file found in {spectral_link}. Skipping...")
#             continue

#         # Load spectral data
#         spectral_data = np.fromfile(dat_files[0], dtype=np.float32)
#         bands = len(spectral_data) // (height * width)
#         spectral_data = spectral_data.reshape(height, bands, width)
#         spectral_data = np.transpose(spectral_data, (2, 0, 1))  # Convert to (H, W, B)

#         spectral_flipped = np.fliplr(spectral_data)


#         # Process each bounding box in "sorted_tensor"
#         for region in row["sorted_tensor"]:
#             x1, y1, x2, y2 = map(int, region)
#             image_segment = spectral_flipped[y1:y2, x1:x2]
#             # image_segment = spectral_data[y1:y2, x1:x2]

#             h, w, c = image_segment.shape

#             # Compute pixels to remove for divisibility by aggregate pixel size
#             remove_h = h % aggregate_pixel_height
#             remove_w = w % aggregate_pixel_width

#             # Crop from edges to prioritize the center
#             top_crop = remove_h // 2
#             bottom_crop = remove_h - top_crop
#             left_crop = remove_w // 2
#             right_crop = remove_w - left_crop

#             # Apply cropping
#             image_segment = image_segment[top_crop:h-bottom_crop, left_crop:w-right_crop]

#             # Ensure dimensions are now divisible by aggregate pixel size
#             h, w, c = image_segment.shape
#             assert h % aggregate_pixel_height == 0 and w % aggregate_pixel_width == 0, "Cropping failed!"

#             # Compute block size
#             block_h, block_w = h // aggregate_pixel_height, w // aggregate_pixel_width

#             # Initialize aggregated array
#             aggregated_array = np.zeros((aggregate_pixel_height, aggregate_pixel_width, c), dtype=np.float32)

#             # Perform pixel aggregation
#             for m in range(aggregate_pixel_height):
#                 for n in range(aggregate_pixel_width):
#                     y_start, y_end = m * block_h, (m + 1) * block_h
#                     x_start, x_end = n * block_w, (n + 1) * block_w

#                     # Average pooling
#                     block = image_segment[y_start:y_end, x_start:x_end]
#                     aggregated_array[m, n] = np.mean(block, axis=(0, 1))

#             # # print every 1000th apple
#             # if index % 1000 == 0:
#             #     aggregated_array = aggregated_array.astype(np.float32) / 65535.0
#             #     aggregated_array = (aggregated_array - aggregated_array.min()) / (aggregated_array.max() - aggregated_array.min())
#             #     print(f'Max value: {np.max(aggregated_array)}, Min value: {np.min(aggregated_array)}')
#             #     red_band = aggregated_array[:, :, 69]
#             #     green_band = aggregated_array[:, :, 52]
#             #     blue_band = aggregated_array[:, :, 18]

#             #     rgb_image = np.stack([red_band, green_band, blue_band], axis=-1)

#             #     # Display image
#             #     plt.imshow(rgb_image)
#             #     plt.axis("off")
#             #     plt.title("RGB Composite from Hyperspectral Data extracted from tensor")
#             #     plt.show()



#             # Append results
#             processed_images.append(aggregated_array)
#             file_metadata.append(row)

#              # Free memory after processing
#             del image_segment  
#             gc.collect() 

#     return processed_images, file_metadata


def xywh_to_xyxy(bbox):
        x, y, w, h = bbox
        xmin = x
        ymin = y
        xmax = x + w
        ymax = y + h
        bbox_array = np.array([xmin, ymin, xmax, ymax])
        bbox_array = bbox_array.astype(int)

        return bbox_array
     
def prep_data(file_list, cultivars, img_size, batch_size, prediction_model, hotencoding=True):

    # Initialize lists to store the batch data
    batch_data = []
    batch_cultivars = []

    prediction_model = prediction_model

    # Load the batch of data from file paths
    for i, file in enumerate(file_list):
        try:
            data = np.load(file)
            if img_size == 40 or img_size == 20:
                data_reduced = data[5:-5, 5:-5, :]
                batch_data.append(data_reduced)
            else:
                batch_data.append(data)
            batch_cultivars.append(cultivars[i])
        except FileNotFoundError:
            print(f"File not found: {file}. Skipping...")
            continue

    # Convert lists to numpy arrays
    batch_data = np.array(batch_data)  # Shape: (batch_size, img_size, img_size, 204)
    batch_cultivars = np.array(batch_cultivars)  # Shape: (batch_size, 6)

    if hotencoding == True:

        if len(batch_data) > 0:
            # Expand cultivar information to match the input data's spatial dimensions
            expanded_cultivars = np.repeat(batch_cultivars[:, np.newaxis, np.newaxis, :], img_size, axis=1)
            expanded_cultivars = np.repeat(expanded_cultivars, img_size, axis=2)

            # Concatenate cultivar information with the original data along the last axis
            combined_data = np.concatenate([batch_data, expanded_cultivars], axis=-1)  # Shape: (batch_size, img_size, img_size, 210)
    else:
        combined_data = batch_data

    # Use the combined data for predictions
    predictions = prediction_model.predict(combined_data)

    # # Convert NumPy array to TensorFlow tensor and move it to GPU
    # combined_data = tf.convert_to_tensor(combined_data, dtype=tf.float32)

    # # Run prediction on GPU
    # predictions = prediction_model(combined_data, training=False)
    # tf.print(predictions)

    return predictions

def process_spectral_images(dataframe, folder_path, loc_link, side, height=512, width=512, aggregate_pixel_height=30, aggregate_pixel_width=30):
    """
    Process hyperspectral images by cropping to fit an exact grid and aggregating pixels.

    Parameters:
    - dataframe: Pandas DataFrame containing image metadata
    - side: Specifies which column to use for spectral folder ('a', 'b', etc.)
    - height: Default image height
    - width: Default image width
    - aggregate_pixel_height: Number of rows in aggregated output
    - aggregate_pixel_width: Number of columns in aggregated output

    Returns:
    - processed_images: List of 15x15 aggregated images
    - file_metadata: List of associated file metadata (rows from dataframe)
    """

    processed_images = []
    file_metadata = []

    for index, row in dataframe.iterrows():
        print(f"Processing {index + 1}/{len(dataframe)}")

        spectral_link = row[f'Spectral_folder_{side}']
        # print(spectral_link)
        # data_file_path = f"{folder_path}/{spectral_link}/results/*.dat"
        # print(data_file_path)
        dat_files = glob.glob(f"{folder_path}{loc_link}{spectral_link}/*.dat")
        
        if not dat_files:
            print(f"No .dat file found in {spectral_link}. Skipping...")
            continue

        # Load spectral data
        spectral_data = np.fromfile(dat_files[0], dtype=np.float32)
        bands = len(spectral_data) // (height * width)
        spectral_data = spectral_data.reshape(height, bands, width)
        spectral_data = np.transpose(spectral_data, (2, 0, 1))  # Convert to (H, W, B)

        spectral_flipped = np.fliplr(spectral_data)

        # Mask pixels 
        mask = row['tensors']['segmentation']
        img_with_mask = spectral_flipped.copy()
        img_with_mask[mask == 0] = 0

        # Obtain bounding box coordinates    
        x, y, w, h = row['tensors']['bbox']
        x1 = int(x)
        y1 = int(y)
        x2 = int(x + w)
        y2 = int(y + h)

        image_segment = img_with_mask[y1:y2, x1:x2]
        # image_segment = spectral_data[y1:y2, x1:x2]

        h, w, c = image_segment.shape

        # Compute pixels to remove for divisibility by aggregate pixel size
        remove_h = h % aggregate_pixel_height
        remove_w = w % aggregate_pixel_width

        # Crop from edges to prioritize the center
        top_crop = remove_h // 2
        bottom_crop = remove_h - top_crop
        left_crop = remove_w // 2
        right_crop = remove_w - left_crop

        # Apply cropping
        image_segment = image_segment[top_crop:h-bottom_crop, left_crop:w-right_crop]

        # Ensure dimensions are now divisible by aggregate pixel size
        h, w, c = image_segment.shape
        assert h % aggregate_pixel_height == 0 and w % aggregate_pixel_width == 0, "Cropping failed!"

        # Compute block size
        block_h, block_w = h // aggregate_pixel_height, w // aggregate_pixel_width

        # Initialize aggregated array
        aggregated_array = np.zeros((aggregate_pixel_height, aggregate_pixel_width, c), dtype=np.float32)

        # Perform pixel aggregation
        for m in range(aggregate_pixel_height):
            for n in range(aggregate_pixel_width):
                y_start, y_end = m * block_h, (m + 1) * block_h
                x_start, x_end = n * block_w, (n + 1) * block_w

                # Average pooling
                block = image_segment[y_start:y_end, x_start:x_end]
                aggregated_array[m, n] = np.mean(block, axis=(0, 1))

        # # print every 1000th apple
        # if index % 1000 == 0:
        #     aggregated_array = aggregated_array.astype(np.float32) / 65535.0
        #     aggregated_array = (aggregated_array - aggregated_array.min()) / (aggregated_array.max() - aggregated_array.min())
        #     print(f'Max value: {np.max(aggregated_array)}, Min value: {np.min(aggregated_array)}')
        #     red_band = aggregated_array[:, :, 69]
        #     green_band = aggregated_array[:, :, 52]
        #     blue_band = aggregated_array[:, :, 18]

        #     rgb_image = np.stack([red_band, green_band, blue_band], axis=-1)

        #     # Display image
        #     plt.imshow(rgb_image)
        #     plt.axis("off")
        #     plt.title("RGB Composite from Hyperspectral Data extracted from tensor")
        #     plt.show()
        # Append results
        processed_images.append(aggregated_array)
        file_metadata.append(row)
         # Free memory after processing
        del image_segment  
        gc.collect() 

    return processed_images, file_metadata


def process_predictions(X_train, Y_train, X_test, Y_test, encoder_train, encoder_test, img_size, batch_size, prediction_model, hotencoding=True):
    # Training predictions
    train_predictions = prep_data(X_train, encoder_train, img_size, batch_size, prediction_model=prediction_model)
    train_predictions_df = pd.DataFrame(train_predictions, columns=["Starch"])
    Actual_train = pd.DataFrame(Y_train)
    Predicted_train = train_predictions_df

    # Test predictions
    predictions_brix = prep_data(X_test, encoder_test, img_size, batch_size, prediction_model=prediction_model)
    image_predictions_df = pd.DataFrame(predictions_brix, columns=["Starch"])
    Actual = pd.DataFrame(Y_test)
    Predicted = image_predictions_df

    return Actual_train, Predicted_train, Actual, Predicted

