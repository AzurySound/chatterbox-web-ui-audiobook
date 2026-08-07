import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

def extract_metadata_from_epub(epub_path):
    """
    Reads an EPUB file and extracts its title and author metadata.
    Returns (title, author).
    """
    try:
        book = epub.read_epub(epub_path)
        
        titles = book.get_metadata('DC', 'title')
        creators = book.get_metadata('DC', 'creator')
        
        title = titles[0][0] if titles else None
        author = creators[0][0] if creators else None
        
        # Strip potential garbage
        if title: title = title.strip()
        if author: author = author.strip()
            
        return title, author
    except Exception as e:
        raise ValueError(f"Failed to read EPUB metadata from {epub_path}: {e}")

def extract_chapters_from_epub(epub_path):
    """
    Reads an EPUB file and extracts text chapter by chapter.
    Returns a list of dictionaries containing 'title' and 'text'.
    """
    try:
        book = epub.read_epub(epub_path)
        chapters = []
        
        # Iterate through all document items
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            content = item.get_content()
            soup = BeautifulSoup(content, 'html.parser')
            
            # Try to find a title for the chapter, fallback to item id
            title = None
            for heading in ['h1', 'h2', 'h3']:
                title_tag = soup.find(heading)
                if title_tag:
                    title = title_tag.get_text(strip=True)
                    break
                    
            if not title:
                title = item.get_name().split('/')[-1].split('.')[0]
                
            # Convert <br> tags to newlines
            for br in soup.find_all('br'):
                br.replace_with('\n\n')
                
            # Append double newlines to the end of block-level elements
            for block in soup.find_all(['p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote']):
                block.append('\n\n')
                
            # Extract text without a separator to keep inline tags (like <i> or <small>) glued to surrounding text
            text = soup.get_text(separator='')
            
            # Clean up excessive newlines
            import re
            text = re.sub(r'\n{3,}', '\n\n', text)
            text = text.strip()
            
            # Only keep chapters that actually have some text content
            if len(text) > 100:  
                chapters.append({
                    'title': title,
                    'text': text
                })
                
        return chapters
    except Exception as e:
        raise ValueError(f"Failed to extract chapters from {epub_path}: {e}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        chapters = extract_chapters_from_epub(sys.argv[1])
        print(f"Extracted {len(chapters)} chapters.")
        for i, ch in enumerate(chapters):
            print(f"Chapter {i+1}: {ch['title']} ({len(ch['text'])} chars)")
