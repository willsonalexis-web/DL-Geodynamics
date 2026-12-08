This README has been updated to coincide with the Final Report workflow.

Execution of the code is as follows, in order: 

0. Open "requirements.txt" to download the needed dependencies. 

1. Download three manual augmented image chips from the three basemaps and custom trained YOLO26-OBB model.
These files were too large to upload to GitHub, and instead have been published to Dropbox.

- The 1994 Chips are available here: https://www.dropbox.com/scl/fi/aglcytewwpjus6r1p5726/1994_Dataset.zip?rlkey=7vmmqgh6dyke6dhuq52x60cup&st=rcukb0md&dl=0

- The 2009-2011 Chips are available here: https://www.dropbox.com/scl/fi/fjpudt9dj6wfjgxghd4en/2009_2011_Dataset.zip?rlkey=7shdfqvgumnbasigt4ifrxaz8&st=2jsfaolx&dl=0

- The 2010-2013 Chips are available here: https://www.dropbox.com/scl/fi/f4uagq0w1qyhknw7fi1bp/2010_2013_Dataset.zip?rlkey=z7x58zxj8c9w6j16np76vdfsg&st=2a58xbst&dl=0

- Finally, the custom wrinkle-ridge dataset that was trained from previous manual data curation as discussed in the Midterm Report and "geographic_positive_YOLO26_full_run.py", and the best model trained on the augmentations is named hand_curated_only_split_wrinkle_ONLY_augmented_safe_3116_RGB_seed123_cVariance_1024res/weights/best.pt, found here: https://www.dropbox.com/scl/fi/m7xwijh9nzvak4caa3elq/hand_curated_only_split_wrinkle_ONLY_augmented_safe_3116_RGB_seed123_cVariance_1024res.zip?rlkey=mela6srsrpd5kdualqvjpp21n&st=h0jzinws&dl=0

- The augmentations performed to train this model are described in the script "Wrinkle_ONLY_Hand_Curated_Data_Augmentation.py"

- For the sake of simplicity and focus on the new findings central to the final report, the rest of this tutorial will focus on the wrinkle ridge experiments, ablation, and geologic analyses applied afterwards.

2. Open "geographic_positive_YOLO26_TEST_run.py" and individually run the three chip datasets. This will predict where the wrinkle ridges are on each chip of each basemap.
3. Open "Wrinkle_Ridge_Database_Compiling_and_Analysis.py" and point the script to the three saved prediction OBBs. This will then compile all relevant information on the predicted wrinkle ridges, and will conduct spatial and temporal geologic analysis on them, outputting rose diagrams, wrinkle ridge mapping on each basemap, and a .txt file with summary statistics.
4. Open "Ablation.py" to run full ablation as was performed by this study. 
