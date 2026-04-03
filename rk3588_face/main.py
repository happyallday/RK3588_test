#!/usr/bin/env python3
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.pipeline import FacePipeline


def main():
    parser = argparse.ArgumentParser(description='RK3588 Face Detection & Recognition')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--register', type=str, help='Register a new face: name:image_path')
    parser.add_argument('--recognize', type=str, help='Image path to recognize')
    parser.add_argument('--output', type=str, help='Output path for result image')
    parser.add_argument('--stats', action='store_true', help='Show database statistics')
    
    args = parser.parse_args()
    
    pipeline = FacePipeline(args.config)
    
    try:
        if args.register:
            parts = args.register.split(':')
            if len(parts) != 2:
                print("Error: --register format should be name:image_path")
                return 1
            
            name, image_path = parts
            success = pipeline.register_face(name, image_path)
            if success:
                print(f"\n[SUCCESS] Registered face: {name}")
            else:
                print(f"\n[FAILED] Failed to register face")
            return 0 if success else 1
        
        if args.recognize:
            results = pipeline.process_image(args.recognize, draw_result=True)
            
            print(f"\n=== Recognition Results ===")
            for i, result in enumerate(results):
                print(f"Face {i+1}: {result.name} (similarity: {result.similarity:.3f})")
            
            if args.output:
                img = pipeline.recognize_and_draw(args.recognize, args.output)
                print(f"Result saved to: {args.output}")
            
            return 0
        
        if args.stats:
            stats = pipeline.get_database_stats()
            print(f"\n=== Database Statistics ===")
            print(f"Total faces: {stats['total_faces']}")
            print(f"Unique names: {stats['unique_names']}")
            print(f"Name distribution: {stats['name_distribution']}")
            return 0
        
        parser.print_help()
        return 0
    
    finally:
        pipeline.release()


if __name__ == '__main__':
    sys.exit(main())