"""File processing modality for various document types - CUSTOM IMPLEMENTATION (JAX Backend)"""

from typing import Optional, Dict, Any
from pathlib import Path
from config import CONFIG


class FileProcessor:
    """Process and extract text from various file types"""
    
    def __init__(self, hidden_dim: int = None):
        self.hidden_dim = hidden_dim or CONFIG.get('hidden_dim', 512)
        
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """Process various file types and extract content"""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            return self._process_pdf(str(file_path))
        elif suffix == '.docx':
            return self._process_docx(str(file_path))
        elif suffix == '.doc':
            return self._process_doc(str(file_path))
        elif suffix == '.txt':
            return self._process_txt(str(file_path))
        elif suffix == '.xlsx':
            return self._process_xlsx(str(file_path))
        elif suffix == '.xls':
            return self._process_xlsx(str(file_path))
        elif suffix == '.csv':
            return self._process_csv(str(file_path))
        else:
            return {'error': f'Unsupported file type: {suffix}'}
    
    def _process_pdf(self, file_path: str) -> Dict[str, Any]:
        """Extract text from PDF files"""
        try:
            import PyPDF2
            
            text_content = []
            metadata = {}
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Get metadata
                metadata['num_pages'] = len(pdf_reader.pages)
                if pdf_reader.metadata:
                    metadata['title'] = pdf_reader.metadata.get('/Title', 'N/A')
                    metadata['author'] = pdf_reader.metadata.get('/Author', 'N/A')
                
                # Extract text from each page
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_content.append(text)
                    except Exception as e:
                        text_content.append(f"[Could not extract page {page_num + 1}]")
            
            full_text = "\n\n".join(text_content)
            
            return {
                'status': 'success',
                'file_type': 'PDF',
                'content': full_text,
                'metadata': metadata,
                'word_count': len(full_text.split())
            }
        except Exception as e:
            return {'error': f'PDF processing error: {str(e)}'}
    
    def _process_docx(self, file_path: str) -> Dict[str, Any]:
        """Extract text from Word documents (.docx)"""
        try:
            from docx import Document
            
            doc = Document(file_path)
            text_content = []
            
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    text_content.append(para.text)
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    text_content.append(" | ".join(row_text))
            
            full_text = "\n".join(text_content)
            
            metadata = {
                'num_paragraphs': len(doc.paragraphs),
                'num_tables': len(doc.tables)
            }
            
            return {
                'status': 'success',
                'file_type': 'DOCX',
                'content': full_text,
                'metadata': metadata,
                'word_count': len(full_text.split())
            }
        except Exception as e:
            return {'error': f'DOCX processing error: {str(e)}'}
    
    def _process_doc(self, file_path: str) -> Dict[str, Any]:
        """Extract text from older Word documents (.doc)"""
        try:
            # Try using python-docx first (supports .doc sometimes)
            try:
                return self._process_docx(file_path)
            except:
                # Fallback: try reading with docx2txt
                import subprocess
                result = subprocess.run(['docx2txt', file_path], capture_output=True, text=True)
                if result.returncode == 0:
                    return {
                        'status': 'success',
                        'file_type': 'DOC',
                        'content': result.stdout,
                        'metadata': {},
                        'word_count': len(result.stdout.split())
                    }
                else:
                    return {'error': 'Could not process .doc file - tool not available'}
        except Exception as e:
            return {'error': f'DOC processing error: {str(e)}'}
    
    def _process_txt(self, file_path: str) -> Dict[str, Any]:
        """Extract text from plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Try different encodings if UTF-8 fails
            if not content:
                with open(file_path, 'r', encoding='latin-1') as file:
                    content = file.read()
            
            word_count = len(content.split())
            line_count = len(content.split('\n'))
            
            return {
                'status': 'success',
                'file_type': 'TXT',
                'content': content,
                'metadata': {
                    'word_count': word_count,
                    'line_count': line_count,
                    'char_count': len(content)
                },
                'word_count': word_count
            }
        except Exception as e:
            return {'error': f'TXT processing error: {str(e)}'}
    
    def _process_xlsx(self, file_path: str) -> Dict[str, Any]:
        """Extract text from Excel files (.xlsx, .xls)"""
        try:
            import pandas as pd
            
            # Read all sheets
            sheets = pd.read_excel(file_path, sheet_name=None)
            
            text_content = []
            metadata = {
                'num_sheets': len(sheets),
                'sheet_names': list(sheets.keys())
            }
            
            for sheet_name, df in sheets.items():
                text_content.append(f"=== Sheet: {sheet_name} ===")
                text_content.append(df.to_string())
                text_content.append("")
            
            full_text = "\n".join(text_content)
            
            return {
                'status': 'success',
                'file_type': 'XLSX',
                'content': full_text,
                'metadata': metadata,
                'word_count': len(full_text.split())
            }
        except Exception as e:
            return {'error': f'XLSX processing error: {str(e)}'}
    
    def _process_csv(self, file_path: str) -> Dict[str, Any]:
        """Extract text from CSV files"""
        try:
            import pandas as pd
            
            df = pd.read_csv(file_path)
            text_content = df.to_string()
            
            metadata = {
                'num_rows': len(df),
                'num_columns': len(df.columns),
                'columns': list(df.columns)
            }
            
            return {
                'status': 'success',
                'file_type': 'CSV',
                'content': text_content,
                'metadata': metadata,
                'word_count': len(text_content.split())
            }
        except Exception as e:
            return {'error': f'CSV processing error: {str(e)}'}
    
    def forward(self, file_path: str) -> str:
        """Process file and return summary description"""
        try:
            result = self.process_file(file_path)
            
            if 'error' in result:
                return f"File processing error: {result['error']}"
            
            file_type = result.get('file_type', 'Unknown')
            word_count = result.get('word_count', 0)
            metadata = result.get('metadata', {})
            
            # Generate description
            desc = []
            desc.append(f"{file_type} File: {word_count} words")
            
            # Add metadata info
            if file_type == 'PDF':
                pages = metadata.get('num_pages', 0)
                desc.append(f"Pages: {pages}")
            elif file_type == 'DOCX':
                paras = metadata.get('num_paragraphs', 0)
                tables = metadata.get('num_tables', 0)
                desc.append(f"Paragraphs: {paras}, Tables: {tables}")
            elif file_type == 'XLSX':
                sheets = metadata.get('num_sheets', 0)
                sheet_names = ", ".join(metadata.get('sheet_names', [])[:3])
                desc.append(f"Sheets: {sheets} ({sheet_names})")
            elif file_type == 'CSV':
                rows = metadata.get('num_rows', 0)
                cols = metadata.get('num_columns', 0)
                desc.append(f"Rows: {rows}, Columns: {cols}")
            
            return " | ".join(desc)
        except Exception as e:
            return f"File processing error: {str(e)}"
