"""
This script downloads and unzips the UEA data from the timeseriesclassification website.
"""

import os
import tarfile
import urllib.request
import urllib.error
import zipfile
import time


def download_and_unzip(url, save_dir, zipname):
    """Downloads and unzips a (g)zip file from a url.

    Args:
        url (str): The url to download from.
        save_dir (str): The directory to save the (g)zip file to.
        zipname (str): The name of the (g)zip file.

    Returns:
        None
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # If the save_dir already contains files (other than a partial zip), assume data exists
    existing_files = [f for f in os.listdir(save_dir) if not f.endswith('.part')]
    if len(existing_files) > 0:
        print("Data already exists in {}".format(save_dir))
        return

    def _download_with_resume(url, dest, max_retries=5, chunk_size=16 * 1024):
        """Download a file with resume and simple retry/backoff.

        This function will write to dest + '.part' while downloading and rename to dest
        on success. If the remote server supports Range requests, interrupted
        downloads will resume.
        """
        part_path = dest + '.part'

        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                # Determine starting point for resume
                existing_size = 0
                if os.path.exists(part_path):
                    existing_size = os.path.getsize(part_path)

                req = urllib.request.Request(url)
                if existing_size > 0:
                    req.add_header('Range', f'bytes={existing_size}-')

                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, 'status', resp.getcode())
                    # If we requested a range and server responds with 200, restart
                    if existing_size > 0 and status == 200:
                        # Server ignored Range; discard partial and restart
                        print('Server did not honor Range; restarting download')
                        os.remove(part_path)
                        existing_size = 0

                    mode = 'ab' if existing_size > 0 else 'wb'
                    with open(part_path, mode) as out:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            out.write(chunk)

                # Verify size if Content-Length provided
                try:
                    with urllib.request.urlopen(url) as head:
                        total = head.getheader('Content-Length')
                except Exception:
                    total = None

                if total is not None:
                    total = int(total)
                    downloaded = os.path.getsize(part_path)
                    if downloaded < total:
                        raise urllib.error.ContentTooShortError(
                            f'retrieval incomplete: got only {downloaded} out of {total} bytes', None
                        )

                # Success: rename
                os.replace(part_path, dest)
                print(f'Downloaded data to {dest}')
                return

            except urllib.error.ContentTooShortError as e:
                print(f'Attempt {attempt}/{max_retries} failed: {e}')
            except urllib.error.URLError as e:
                print(f'Attempt {attempt}/{max_retries} failed: {e}')
            except Exception as e:
                print(f'Attempt {attempt}/{max_retries} unexpected error: {e}')

            # Backoff before retrying
            backoff = 2 ** attempt
            print(f'Retrying in {backoff}s...')
            time.sleep(backoff)

        raise RuntimeError(f'Failed to download {url} after {max_retries} attempts')

    _download_with_resume(url, zipname)

    # Extract
    if zipname.split(".")[-1] == "gz":
        with tarfile.open(zipname, "r:gz") as tar:
            tar.extractall(save_dir)
    else:
        with zipfile.ZipFile(zipname, "r") as zipf:
            zipf.extractall(save_dir)


if __name__ == "__main__":
    data_dir = "data_dir"
    url = (
        "http://www.timeseriesclassification.com/aeon-toolkit/Archives"
        "/Multivariate2018_arff.zip"
    )
    save_dir = data_dir + "/raw/UEA/"
    zipname = save_dir + "uea.zip"
    download_and_unzip(url, save_dir, zipname)
