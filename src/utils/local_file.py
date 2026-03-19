import pathlib
import tkinter as tk
from tkinter import filedialog
import warnings

warnings.filterwarnings(action='ignore')


class LocalFile:
    """
    Get access to file Dialog and selecting a file
    or folder.

    This class has 
        1. Class variable EXTENSIONS:: Restricts the types of for this app
        2. Method:: get_file: Gets a file path
        3. Method:: get_folder: Gets a list of file path in a folder
    """

    EXTENSIONS = ['jpg', 'png', 'jpeg']
    
    def __init__(self):
        self.root = tk.Tk()

        # Hide the tkinter window
        self.root.withdraw()


    def get_file(self, ext=None)->str:
        """Returns a file path or empty string"""

        # get all the stored extensions into the a list of tuples
        _types: list[tuple] = []
        for ext in self.EXTENSIONS:
            if ext == 'jpg':
                _types.append(('JPG File', '.jpg'))
            if ext == 'png':
                _types.append(('PNG File', '.png'))
            if ext == 'jpeg':
                _types.append(('JPEG File', '.jpeg'))
            
        # open the file dialog 
        self.root.attributes('-topmost', True)
        filepath = filedialog.askopenfilename(filetypes=_types)

        # destroy the tkinter instance
        self.root.destroy()
        return filepath
    

    def folder_path(self):
        folder_path = filedialog.askdirectory(parent=self.root)

        if folder_path == '':
            self.root.destroy()
            return []
        
        return pathlib.Path(folder_path)


    def get_folder(self, filter_by_extension=True) -> list:

        """Return list containing file paths (excluding subfolders)"""

        folder_path = self.folder_path()
        
        if filter_by_extension:
            # Get only files with allowed extensions
            files = []
            for ext in self.EXTENSIONS:
                files.extend(folder_path.glob(f'*.{ext}'))
        else:
            # Get all files excluding directories
            files = [item for item in folder_path.iterdir() if item.is_file()]

        self.root.destroy()
        return files    
 
 
    def get_fire_dataset_folder(self):
        """
        Fetch folder containing 'fire' and 'non_fire' subfolders
        Returns: (fire_images, non_fire_images)
        """
        # Get the main dataset folder
        dataset_folder = filedialog.askdirectory(
            title="Select dataset folder containing 'fire' and 'non_fire' folders", 
            parent=self.root
        )
        
        if dataset_folder == '':
            return [], []
        
        dataset_path = pathlib.Path(dataset_folder)
        
        # Get fire images
        fire_folder = dataset_path / "fire"
        fire_images = list(fire_folder.glob("*.*")) if fire_folder.exists() else []
        
        # Get non_fire images  
        non_fire_folder = dataset_path / 'nofire'
        non_fire_images = list(non_fire_folder.glob("*.*")) if non_fire_folder.exists() else []

        # if non_fire_folder == []:
        #     non_fire_folder = dataset_path / 'nofire'
        #     non_fire_images = list(non_fire_folder.glob("*.*")) if non_fire_folder.exists() else []

        
        self.root.destroy()
        
        print(f"Found {len(fire_images)} fire images and {len(non_fire_images)} non-fire images")
        return fire_images, non_fire_images

