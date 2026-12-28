DAY 22 - RED FLAG IMAGE BATCH (10-29) - DOWNLOAD HELPER

IMPORTANT
This ZIP is NOT a ZIP containing the 20 image files. It contains a source manifest and a Windows PowerShell downloader. The current ChatGPT file workspace could not retrieve the remote image bytes, so I cannot honestly provide the requested photo archive here.

HOW TO USE
1. In your project root, create a folder named:
   day22_red_positive_downloader
2. Extract all three ZIP contents into that folder.
3. Open VS Code PowerShell in your project root, then run:
   cd .\day22_red_positive_downloader
   Set-ExecutionPolicy -Scope Process Bypass
   .\Download-Day22-Red-Images.ps1
4. Successful downloads are saved in:
   .\day22_red_positive_downloads\
5. The script creates DOWNLOAD_REPORT.csv with successful and failed sources.

IMPORTANT FOR THE DATASET
- These are candidate sources, not pre-approved training images. The 20 entries have not been independently downloaded and inspected at full resolution in your local environment.
- Inspect every downloaded file. Reject any image where a physical racing Red flag is not clearly visible, the flag is too small/blurry, or the image duplicates one of your existing nine images.
- Only two entries in this manifest point to Commons files whose pages list CC BY 2.0 (entries 28 and 29). Preserve author attribution and the licence link.
- Getty previews are rights-managed. Other non-Commons sources have no clear reusable licence in the manifest. Do not assume they are free to use, and do not publish or push them to GitHub without permission or a suitable licence.
- Downloading a file does not grant copyright permission. Confirm the licence/permission before using it in a public dataset or repository.
- No labels are included. Annotate approved images with YOLO rectangles in MakeSense (Red class ID 1); annotate any other visible target flag class as well.

Filenames are reserved as red_positive_10 through red_positive_29. The script retains the image format reported by each source where possible (.jpg/.png/.webp/.avif).
