import os
import json
from io import BytesIO
import hashlib
from dotenv import load_dotenv
from minio import Minio
from minio.error import S3Error
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import sys
import gdown
from googleapiclient.discovery import build
from google.oauth2 import service_account
import io
from googleapiclient.http import MediaIoBaseDownload

load_dotenv()

def get_minio_client():
    try:
        client = Minio(
            os.environ.get("MINIO_ENDPOINT", "localhost:9000"),
            access_key=os.environ.get("MINIO_ACCESS_KEY", "minio"),
            secret_key=os.environ.get("MINIO_SECRET_KEY", "minio123"),
            secure=False
        )
        client.bucket_exists("test")  # Test connection
        print("MinIO connection successful")
        return client
    except S3Error as e:
        raise Exception(f"Failed to connect to MinIO: {e}")

def init_minio():
    """Tạo bucket structure trong MinIO"""
    print("\n Starting MinIO buckets...")

    client = get_minio_client()

    bucket_name = "legal-docs"

    # Tạo bucket
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)
        print(f"Bucket created: {bucket_name}")
    else:
        print(f"Bucket already exists: {bucket_name}")

    # Tạo folder structure (bằng cách upload file rỗng)
    folders = [
        "bronze/pdf/",
        "bronze/docx/",
        "bronze/txt/",
        "silver/structured/",
        "silver/validated/",
        "gold/embeddings/",
        "gold/training/"
    ]

    for folder in folders:
        try:
            client.put_object(
                bucket_name,
                folder + ".keep",
                BytesIO(b""),
                length=0
            )
        except S3Error:
            pass

    print("Folder structure created")
    return client, bucket_name


def init_postgres():
    """Tạo tables trong PostgreSQL"""
    print("\nCreate PostgreSQL tables...")

    conn = psycopg2.connect(
        dbname=os.environ.get("POSTGRES_DB", "legal_db"),
        user=os.environ.get("POSTGRES_USER", "admin"),
        password=os.environ.get("POSTGRES_PASSWORD", "1234"),
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432")
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cursor = conn.cursor()

    # Tạo tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            file_name VARCHAR(255) NOT NULL,
            file_path VARCHAR(500) NOT NULL,
            file_type VARCHAR(10) NOT NULL,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            processed_date TIMESTAMP,
            status VARCHAR(50) DEFAULT 'pending',
            layer VARCHAR(20) DEFAULT 'bronze',
            checksum VARCHAR(64),
            version INT DEFAULT 1,
            metadata JSONB,
            bronze_id INT REFERENCES documents(id),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id SERIAL PRIMARY KEY,
            document_id INT REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            embedding_id VARCHAR(100),
            metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS processing_logs (
            id SERIAL PRIMARY KEY,
            document_id INT REFERENCES documents(id),
            stage VARCHAR(50),
            status VARCHAR(20),
            error_message TEXT,
            processing_time FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Tạo indexes
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
        CREATE INDEX IF NOT EXISTS idx_documents_layer ON documents(layer);
        CREATE INDEX IF NOT EXISTS idx_documents_checksum ON documents(checksum);
        CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id);
    """)

    print("Tables, indexes created")

    cursor.close()
    conn.close()

def compute_checksum(file_path):
    """Tính checksum MD5 của file"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def upload_file(client, bucket, file_path, layer='bronze'):
    """Upload file vào MinIO với kiểm tra duplicate/update"""
    file_name = os.path.basename(file_path)
    file_type = os.path.splitext(file_name)[1][1:].lower()  # pdf, docx, txt
    if file_type not in ['pdf', 'docx', 'txt']:
        raise ValueError("Only for pdf,txt,docx type file")

    checksum = compute_checksum(file_path)
    prefix = f"{layer}/{file_type}/"
    key = prefix + file_name

    # Kết nối PostgreSQL để kiểm tra
    conn = psycopg2.connect(
        dbname=os.environ.get("POSTGRES_DB", "legal_db"),
        user=os.environ.get("POSTGRES_USER", "admin"),
        password=os.environ.get("POSTGRES_PASSWORD", "1234"),
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432")
    )
    cursor = conn.cursor()

    try:
        # Kiểm tra nếu file tồn tại dựa trên file_name
        cursor.execute(
            sql.SQL("SELECT id, checksum, version FROM documents WHERE file_name = %s AND layer = %s ORDER BY version DESC LIMIT 1"),
            (file_name, layer)
        )
        existing = cursor.fetchone()

        if existing:
            existing_id, existing_checksum, existing_version = existing
            if existing_checksum == checksum:
                print(f"File {file_name} exist.")
                return existing_id  # Trả về ID hiện tại
            else:
                # Update phiên bản mới
                new_version = existing_version + 1
                with open(file_path, 'rb') as f:
                    client.put_object(bucket, key, f, os.path.getsize(file_path), content_type=f'application/{file_type}')
                print(f"Updated {file_name} to version {new_version}")

                # Update DB
                cursor.execute(
                    sql.SQL("""
                        UPDATE documents SET 
                            checksum = %s, 
                            version = %s, 
                            updated_at = CURRENT_TIMESTAMP, 
                            status = 'updated' 
                        WHERE id = %s
                    """),
                    (checksum, new_version, existing_id)
                )
                conn.commit()
                return existing_id
        else:
            # Upload mới
            with open(file_path, 'rb') as f:
                client.put_object(bucket, key, f, os.path.getsize(file_path), content_type=f'application/{file_type}')
            print(f"Uploaded new file {file_name}")

            # Insert vào DB
            cursor.execute(
                sql.SQL("""
                    INSERT INTO documents (file_name, file_path, file_type, checksum, layer, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                """),
                (file_name, key, file_type, checksum, layer, 'uploaded')
            )
            new_id = cursor.fetchone()[0]
            conn.commit()
            return new_id

    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cursor.close()
        conn.close()

def download_file(client, bucket, key, download_path):
    try:
        client.fget_object(bucket, key, download_path)
        print(f"Downloaded {key} to {download_path}")
    except S3Error as e:
        print(f"Error downloading {key}: {e}")
        raise
def download_folder_from_gdrive(folder_id, output_dir="data"):
    """Tải toàn bộ file trong một thư mục Google Drive về local"""
    SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
    SERVICE_ACCOUNT_FILE = 'credentials.json'  # file bạn tải về

    creds = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=SCOPES
    )

    service = build('drive', 'v3', credentials=creds)

    os.makedirs(output_dir, exist_ok=True)
    print(f"\n Downloading files from folder: {folder_id}")

    query = f"'{folder_id}' in parents and trashed=false"
    results = service.files().list(q=query, fields="files(id, name)").execute()
    files = results.get('files', [])

    if not files:
        print(" Folder is empty.")
        return []

    downloaded_files = []
    for f in files:
        file_id = f['id']
        file_name = f['name']
        file_path = os.path.join(output_dir, file_name)

        request = service.files().get_media(fileId=file_id)
        fh = io.FileIO(file_path, 'wb')
        downloader = MediaIoBaseDownload(fh, request)

        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"  Downloading {file_name}: {int(status.progress() * 100)}%")
        print(f"  Saved: {file_path}")

        downloaded_files.append(file_path)

    return downloaded_files

def upload_json(client, bucket, key, data):
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            print(f"Created bucket {bucket}")
        json_bytes = BytesIO(json.dumps(data, indent=4).encode('utf-8'))
        client.put_object(bucket, key, json_bytes, length=json_bytes.getbuffer().nbytes, content_type='application/json')
        print(f"Uploaded {key} to {bucket}")
    except S3Error as e:
        print(f"Error uploading {key} to {bucket}: {e}")
        raise

def download_json(client, bucket, key):
    try:
        response = client.get_object(bucket, key)
        data = json.loads(response.data.decode('utf-8'))
        print(f"Downloaded {key} from {bucket}")
        return data
    except S3Error as e:
        print(f"Error downloading {key} from {bucket}: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in {key}: {e}")
        return None

def list_objects(client, bucket, prefix=""):
    try:
        if not client.bucket_exists(bucket):
            print(f"Bucket {bucket} does not exist")
            return []
        objects = client.list_objects(bucket, prefix=prefix, recursive=True)
        object_names = [obj.object_name for obj in objects if not obj.object_name.endswith('.keep')]
        print(f"Found {len(object_names)} objects in {bucket}/{prefix}")
        return object_names
    except S3Error as e:
        print(f"Error listing objects in {bucket}/{prefix}: {e}")
        return []

if __name__ == "__main__":
    print("Create PostgreSQL tables...")
    init_postgres()

    print("\nInit MinIO buckets...")
    client, bucket = init_minio()

    # 🔹 1. Tải file từ thư mục Google Drive
    folder_id = "1XudzmEKVMBXZOuJn5B183ULVOQcrcwy4"
    downloaded_files = download_folder_from_gdrive(folder_id)

    # 🔹 2. Upload từng file lên MinIO
    for file_path in downloaded_files:
        upload_file(client, bucket, file_path, layer='silver')

    print(" All files uploaded successfully!")


