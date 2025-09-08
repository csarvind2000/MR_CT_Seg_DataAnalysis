##Thigh Segmentation

#Create a conda enviroment  

- conda create --name ailive python=3.10

#Step 1: Dicom 2 nifti conversion 

- Install the following 

- conda install -c conda-forge dcm2niix -y
- pip install pydicom pandas tqdm